# Dynamic Retrieval Head Routing

本仓库为硕士论文《动态检索头路由与轻量残差补偿》的核心代码实现。

## 核心文件
- `ultimate_router.py`: 实现了动态熵探针（Dynamic Entropy Probe）、原生 RoPE 与兼容 KV Cache 的非对称注意力机制。
- `paper_benchmark_7b.py`: 用于 NIAH 大海捞针任务的端到端评测脚本（支持对比 Random / Static / Ours 三种策略）。
- `动态检索头路由 + 轻量残差补偿.docx`: 论文草稿。

## 运行说明
目前代码已在本地 CPU 环境（Qwen-0.5B 模型）完成闭环验证。在云端 GPU 环境（Qwen-7B 模型）下可获得更显著的对比数据。