# InfraTech 仓库导读

InfraTech 收录了大模型训练、推理、性能优化和硬件基础的专题文章，并为部分主题提供 Python Notebook。它从模型如何处理请求出发，延伸到显存管理、跨卡通信、性能分析和强化学习后训练。 [InfraTech 仓库 README](https://github.com/CalvinXKY/InfraTech#readme)

- **适合阶段**：了解大模型基础后，开始学习推理服务和分布式训练。
- **前置知识**：能阅读 Python，了解 Transformer 注意力、token 和 GPU 显存的基本概念。阅读实现时，有 PyTorch 张量操作经验会更容易跟上。
- **练习与适用范围**：仓库提供可单独阅读和运行的 Notebook，运行条件以各 Notebook 为准。下方导读聚焦 Nano-vLLM；各专题原文与 Notebook 的对应关系见 [InfraTech 篇内链接读书笔记](infratech-linked-reading.md)。
- **资料核对日期**：2026-12-04。

## 仓库覆盖的主题

| 方向 | 内容 |
| --- | --- |
| 推理基础与框架 | Prefill、Decode、采样、量化和投机解码，以及 Nano-vLLM、vLLM、SGLang 如何调度请求和管理 KV cache。 [推理练习](https://github.com/CalvinXKY/InfraTech/tree/main/llm_infer) |
| 推理性能优化 | GPU/NPU 性能分析、多卡并行和负载均衡，以及 Prefill 与 Decode 分离时的 KV cache 传输。 [推理提速案例](https://github.com/CalvinXKY/InfraTech#-推理提速经验分享) |
| 训练与强化学习 | 手写 MLP、PyTorch 自动求导和集合通信，以及 slime、vime 如何处理训练与推理共卡、角色切换和权重同步。 [训练练习](https://github.com/CalvinXKY/InfraTech/tree/main/deeplearning_framework) · [强化学习资料](https://github.com/CalvinXKY/InfraTech#rl框架) |
| 模型架构与工具 | DeepSeek、Qwen、Kimi 等模型涉及的注意力、位置编码和 MoE，以及模型架构对照、显存分析和计算利用率估算工具。 [模型目录](https://github.com/CalvinXKY/InfraTech/tree/main/models) · [辅助工具](https://github.com/CalvinXKY/InfraTech#️辅助工具) |

## Nano-vLLM 文章与配套练习

文章以一个请求为例，串起输入分词、Prefill、逐 token Decode、采样和文本解码。调度器决定每轮运行哪些请求，Block Manager 分配和回收 KV cache 块，Model Runner 执行模型计算。文章还介绍了持续批处理如何让新请求及时加入、分页注意力如何按块管理缓存，以及前缀缓存如何避免重复计算。 [Nano-vLLM 原文](https://zhuanlan.zhihu.com/p/2008285806222132143)

配套 Notebook 把这条流程拆成独立示例，包含 token 编解码、物理显存槽位计算、KV cache 块的容量与分配回收、Prefill 和 Decode 的注意力计算，以及 CUDA Graph。读完文章后，可以在 Block Manager 示例中跟踪块表变化，再观察 Prefill 和 Decode 传入注意力算子的数据有什么区别。 [Nano-vLLM 配套 Notebook](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/nano_vllm.ipynb)

[返回资料索引](resources.md)
