import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "./hf_cache"
os.environ["HF_ENABLE_SAFETENSORS_PREAD"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# =====================================================================
# 核心补丁：手写原生 PyTorch 组件，彻底摆脱 transformers 版本依赖
# =====================================================================
def safe_rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def safe_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (safe_rotate_half(q) * sin)
    k_embed = (k * cos) + (safe_rotate_half(k) * sin)
    return q_embed, k_embed


def safe_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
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
        cos = emb.cos()
        sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# =====================================================================
# 模块一：高级动态路由配置
# =====================================================================
class RouterConfig:
    def __init__(self, top_k_ratio=0.3, residual_alpha=0.15):
        self.top_k_ratio = top_k_ratio
        self.residual_alpha = residual_alpha

    # =====================================================================


# 模块二：动态检索头探针
# =====================================================================
class DynamicRetrievalProbe(nn.Module):
    def __init__(self, config: RouterConfig, num_heads: int):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.top_k = max(1, int(num_heads * config.top_k_ratio))
        self.register_buffer("history_entropy", torch.zeros(1, num_heads))

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        bsz = attn_weights.shape[0]
        last_token_weights = attn_weights[:, :, -1, :]
        entropy = -torch.sum(last_token_weights * torch.log(last_token_weights + 1e-9), dim=-1)
        _, indices = torch.topk(entropy, k=self.top_k, dim=-1, largest=False)

        active_mask = torch.zeros(bsz, self.num_heads, device=attn_weights.device)
        active_mask.scatter_(1, indices, 1.0)
        self.history_entropy = entropy.mean(dim=0).detach()
        return active_mask


# =====================================================================
# 模块三：终极 Wrapper (修复返回值格式)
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

        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.o_proj = original_attn.o_proj

        self.rotary_emb = SafeRotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=getattr(self.config, "max_position_embeddings", 32768),
            base=getattr(self.config, "rope_theta", 1000000.0)
        )

        self.probe = DynamicRetrievalProbe(config, self.num_heads)

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:  # 修复：只返回2个值

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if hasattr(past_key_value, "get_seq_length"):
                kv_seq_len += past_key_value.get_seq_length(self.layer_idx)
            else:
                kv_seq_len += past_key_value[0].shape[-2]

        if position_ids is None:
            position_ids = torch.arange(kv_seq_len - q_len, kv_seq_len, device=hidden_states.device).unsqueeze(0)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = safe_apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            if hasattr(past_key_value, "update"):
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx,
                                                                 {"sin": sin, "cos": cos})
            else:
                key_states = torch.cat([past_key_value[0], key_states], dim=2)
                value_states = torch.cat([past_key_value[1], value_states], dim=2)

        new_kv = past_key_value if hasattr(past_key_value, "update") else (key_states, value_states)
        if not use_cache:
            new_kv = None

        key_states_expanded = safe_repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = safe_repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        active_mask = self.probe(attn_weights)

        attn_output = torch.matmul(attn_weights, value_states_expanded)

        out_reshaped = attn_output.transpose(1, 2)
        mask_expanded = active_mask.view(bsz, 1, self.num_heads, 1)

        global_residual = out_reshaped.mean(dim=2, keepdim=True)
        alpha = self.probe.config.residual_alpha

        inactive_residual = out_reshaped * (1 - alpha) + global_residual * alpha
        final_out = mask_expanded * out_reshaped + (1 - mask_expanded) * inactive_residual

        final_out = final_out.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(final_out)

        # 修复点：只返回 2 个值，迎合魔改版的 DecoderLayer 解包逻辑
        return attn_output, new_kv


# =====================================================================
# 模块四：端到端测试流水线 (强制关闭 use_cache)
# =====================================================================
def run_pipeline():
    model_name = "Qwen/Qwen1.5-0.5B-Chat"
    print(f"正在加载模型 {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, device_map="cpu"
    )

    print("[+] 启动终极无缝替换引擎...")
    config = RouterConfig(top_k_ratio=0.3, residual_alpha=0.15)

    for layer_idx, layer in enumerate(model.model.layers):
        original_attn = layer.self_attn
        advanced_attn = AdvancedQwen2Attention(original_attn, config)
        advanced_attn.layer_idx = layer_idx
        layer.self_attn = advanced_attn

    print("[+] 注入完成。")

    context = (
        "在这个充满未知的世界里，我们经常需要寻找一些关键信息。"
        "今天，研究团队在深海的某个角落发现了一个神秘的金属盒子。"
        "经过仔细清理，盒子上浮现出一行清晰的数字代码：8442。"
        "这个数字可能隐藏着人类文明的下一个突破口。"
        "研究团队决定将其带回实验室进行进一步分析。"
    )
    prompt = f"<|im_start|>system\n你是一个精准的信息提取助手。<|im_end|>\n<|im_start|>user\n文本：{context}\n问题：盒子上的数字代码是多少？<|im_end|>\n<|im_start|>assistant\n代码是"

    inputs = tokenizer(prompt, return_tensors="pt")

    print("\n[+] 开始推理 (关闭 use_cache 以兼容当前环境)...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=15,
            do_sample=False,
            use_cache=False,  # 修复点：强制关闭缓存
            pad_token_id=tokenizer.eos_token_id
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n[模型输出结果]")
    print(result)

    answer_part = result.split("代码是")[-1].strip()
    if "8442" in answer_part:
        print("\n[✔] 大成功！完全脱离版本依赖的高级模块成功提取了信息！")
    else:
        print("\n[✖] 提取失败。")


if __name__ == "__main__":
    run_pipeline()