import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "./hf_cache"
os.environ["HF_ENABLE_SAFETENSORS_PREAD"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import math
import gc
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# =====================================================================
# 模块一：手写原生 PyTorch 组件
# =====================================================================
def safe_rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def safe_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (safe_rotate_half(q) * sin), (k * cos) + (safe_rotate_half(k) * sin)


def safe_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1: return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class SafeRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=32768, base=1000000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


# =====================================================================
# 模块二：动态路由配置与探针
# =====================================================================
class RouterConfig:
    def __init__(self, top_k_ratio=0.3, residual_alpha=0.15):
        self.top_k_ratio = top_k_ratio
        self.residual_alpha = residual_alpha


class DynamicRetrievalProbe(nn.Module):
    def __init__(self, config: RouterConfig, num_heads: int):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.top_k = max(1, int(num_heads * config.top_k_ratio))

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        bsz = attn_weights.shape[0]
        last_token_weights = attn_weights[:, :, -1, :]
        entropy = -torch.sum(last_token_weights * torch.log(last_token_weights + 1e-9), dim=-1)
        _, indices = torch.topk(entropy, k=self.top_k, dim=-1, largest=False)
        active_mask = torch.zeros(bsz, self.num_heads, device=attn_weights.device)
        active_mask.scatter_(1, indices, 1.0)
        return active_mask


# =====================================================================
# 模块三：高级非对称注意力模块
# =====================================================================
class AdvancedQwen2Attention(nn.Module):
    def __init__(self, original_attn, config: RouterConfig):
        super().__init__()
        self.config = original_attn.config
        self.hidden_size = self.config.hidden_size
        self.num_heads = self.config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = getattr(self.config, "num_key_value_heads", self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.layer_idx = getattr(original_attn, "layer_idx", 0)
        self.q_proj, self.k_proj = original_attn.q_proj, original_attn.k_proj
        self.v_proj, self.o_proj = original_attn.v_proj, original_attn.o_proj
        self.rotary_emb = SafeRotaryEmbedding(self.head_dim, getattr(self.config, "max_position_embeddings", 32768),
                                              getattr(self.config, "rope_theta", 1000000.0))
        self.probe = DynamicRetrievalProbe(config, self.num_heads)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1,
                                                                                                                    2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1,
                                                                                                                      2)

        kv_seq_len = key_states.shape[-2] + (
            past_key_value[0].shape[-2] if past_key_value and not hasattr(past_key_value, "get_seq_length") else 0)
        if position_ids is None: position_ids = torch.arange(kv_seq_len - q_len, kv_seq_len).unsqueeze(0)
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = safe_apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None and not hasattr(past_key_value, "update"):
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        key_states_expanded = safe_repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = safe_repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None: attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        active_mask = self.probe(attn_weights)
        attn_output = torch.matmul(attn_weights, value_states_expanded).transpose(1, 2)

        mask_expanded = active_mask.view(bsz, 1, self.num_heads, 1)
        global_residual = attn_output.mean(dim=2, keepdim=True)
        alpha = self.probe.config.residual_alpha

        inactive_residual = attn_output * (1 - alpha) + global_residual * alpha
        final_out = mask_expanded * attn_output + (1 - mask_expanded) * inactive_residual

        final_out = final_out.reshape(bsz, q_len, self.hidden_size)
        return self.o_proj(final_out), None


# =====================================================================
# 模块四：数据生成与原地评估逻辑
# =====================================================================
def generate_paper_niah_data(num_samples=2, target_len=200):
    dataset = []
    filler_text = "深度学习是机器学习的一个分支。它使用多层神经网络来提取特征。" * 10
    for _ in range(num_samples):
        needle = str(random.randint(10000, 99999))
        filler = filler_text[:target_len]
        pos_type = random.choice(["前段", "中段", "后段"])
        insert_idx = len(filler) // 10 if pos_type == "前段" else (
            len(filler) // 2 if pos_type == "中段" else len(filler) * 9 // 10)
        context = filler[:insert_idx] + f" 【核心机密】记住这个密码：{needle}。 " + filler[insert_idx:]
        prompt = f"<|im_start|>system\n你是一个精准的信息提取助手。<|im_end|>\n<|im_start|>user\n文本：{context}\n问题：核心机密里的密码是多少？<|im_end|>\n<|im_start|>assistant\n密码是"
        dataset.append({"prompt": prompt, "answer": needle, "pos": pos_type})
    return dataset


def evaluate_with_mode(model, tokenizer, dataset, method_name, mode):
    original_attns = [layer.self_attn for layer in model.model.layers]
    config = RouterConfig(top_k_ratio=0.3, residual_alpha=0.15)

    for layer_idx, layer in enumerate(model.model.layers):
        advanced_attn = AdvancedQwen2Attention(original_attns[layer_idx], config)
        advanced_attn.layer_idx = layer_idx
        if mode == "random":
            advanced_attn.probe.forward = lambda w: torch.tensor(
                [[1.0 if i in torch.randperm(w.shape[1])[:advanced_attn.probe.top_k] else 0.0 for i in
                  range(w.shape[1])]]).to(w.device)
        elif mode == "static":
            advanced_attn.probe.forward = lambda w: torch.tensor(
                [[1.0 if i < advanced_attn.probe.top_k else 0.0 for i in range(w.shape[1])]]).to(w.device)
        layer.self_attn = advanced_attn

    correct = 0
    print(f"\n>>> 正在评估: {method_name}")
    for i, data in enumerate(dataset):
        inputs = tokenizer(data["prompt"], return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False, use_cache=False,
                                     pad_token_id=tokenizer.eos_token_id)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer_part = result.split("密码是")[-1].strip().replace("。", "")

        if data["answer"] in answer_part:
            correct += 1
            print(f"[{i + 1}/{len(dataset)}] {data['pos']} | 目标:{data['answer']} | 输出:{answer_part[:10]} | ✔")
        else:
            print(f"[{i + 1}/{len(dataset)}] {data['pos']} | 目标:{data['answer']} | 输出:{answer_part[:10]} | ✖")

    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn = original_attns[layer_idx]
    gc.collect()

    return (correct / len(dataset)) * 100


if __name__ == "__main__":
    # 核心妥协：换回能跑通的 0.5B 模型，并强制低内存模式
    model_name = "Qwen/Qwen1.5-0.5B-Chat"
    print(f"正在加载 {model_name} (强制低内存模式)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True  # 必须加上这个，防止加载时爆内存
    )

    dataset = generate_paper_niah_data(num_samples=2, target_len=200)

    acc_rand = evaluate_with_mode(model_base, tokenizer, dataset, "Random Routing", mode="random")
    acc_stat = evaluate_with_mode(model_base, tokenizer, dataset, "Static Routing", mode="static")
    acc_ours = evaluate_with_mode(model_base, tokenizer, dataset, "Ours (Dynamic)", mode="dynamic")

    print("\n" + "=" * 50)
    print("【最终实验结果 (200 长度 / 30% KV 预算)】")
    print(f"Random Routing:  {acc_rand:.2f}%")
    print(f"Static Routing:  {acc_stat:.2f}%")
    print(f"Ours (Dynamic):  {acc_ours:.2f}%")
    print("=" * 50)