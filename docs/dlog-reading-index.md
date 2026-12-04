# dlog 公开文章逐篇阅读索引

以下按学习顺序重排杜子源 dlog 归档中的 46 篇公开文章。每篇保留原文链接和一条阅读要点，阅读核对日期为 2026-12-04。公开索引和项目目录中的部分章节只标示范围，以作者开放的正文为界。 [博客首页](https://dlog.com.cn/) · [文章归档](https://dlog.com.cn/archive/)

- **入门**　建议先从 CUDA 线程索引、矩阵加法和规约任选一篇边读边实现。
- **专项**　推理可按 V0–V5 阅读公开章节，训练可从数据并行与流水线调度进入，再参照作者四卡基准的配置。
- **示例**　算子系列包含实现或代码入口。性能数据是作者指定环境下的结果，本索引未复现实验。

## CUDA 学习之路（17 篇）

| 原文 | 阅读要点 |
| --- | --- |
| [GPU 算子开发概览](https://dlog.com.cn/posts/cuda00/cuda%E5%AD%A6%E4%B9%A0%E4%B9%8B%E8%B7%AF/) | 用 PyTorch、Triton 和 CUDA 表达同类计算，建立何时值得手写内核的判断。 |
| [CUDA 开发环境搭建](https://dlog.com.cn/posts/cuda01/%E7%8E%AF%E5%A2%83%E9%85%8D%E7%BD%AE/) | 区分 GPU 驱动、工具链、PyTorch/Triton 运行环境与容器接入，先让最小程序跑通。 |
| [C/C++ 编程基础](https://dlog.com.cn/posts/cuda02/cpp%E5%9B%9E%E9%A1%BE/) | 为读写 CUDA 补齐数据布局、内存、编译与构建、抽象和并发。 |
| [GPU 架构与 CUDA 编程模型](https://dlog.com.cn/posts/cuda03/cuda%E7%BC%96%E7%A8%8B%E6%A6%82%E8%BF%B0/) | 把 Grid、Block、Thread 的软件抽象与 SM、Warp 的硬件执行对上。 |
| [CUDA 线程索引与坐标映射](https://dlog.com.cn/posts/cuda04/cuda%E5%85%A8%E5%B1%80%E5%9D%90%E6%A0%87%E8%AE%A1%E7%AE%97/) | 从一维到三维推导全局坐标，关注展平、边界检查和连续访问所在的维度。 |
| [Element-wise 原理与实现](https://dlog.com.cn/posts/cuda05/element_wise/) | 逐元素算子通常计算量小，从访存、并行映射和复用寻找优化空间。 |
| [PyTorch CUDA 扩展与算子接入](https://dlog.com.cn/posts/cuda06/cuda_with_pytorch/) | 比较即时编译、源文件加载和 CUDAExtension 打包，并展示怎样接入自动微分。 |
| [Element-wise 的 OneFlow 源码](https://dlog.com.cn/posts/cuda07/one_flow/) | 沿公开接口、分派、网格和内核层阅读，观察对齐向量化和 Apply2 的适用条件。 |
| [Reduce 实现与优化](https://dlog.com.cn/posts/cuda08/reduce01/) | 从串行基线过渡到分块树形归约，对比取模、访存、末级 Warp 与 Grid-Stride 的成本。 |
| [Reduce 的 CUB 源码](https://dlog.com.cn/posts/cuda09/cub/) | 把归约分成线程、Warp、Block 和设备层，观察模板分派怎样为架构和数据规模选择路径。 |
| [Softmax 原理与优化](https://dlog.com.cn/posts/cuda10/softmax/) | 从减最大值的稳定计算过渡到按块与在线实现，对照 CUDA、Triton 和 PyTorch。 |
| [Normalization 原理与方法](https://dlog.com.cn/posts/cuda11/norm/) | 区分 BatchNorm、LayerNorm、RMSNorm 的统计范围、训练推理行为和 Transformer 场景。 |
| [Normalization 实现与优化](https://dlog.com.cn/posts/cuda12/norm/) | 从 PyTorch 接口到 Triton、CUDA 和 OneFlow 实现，理解 Welford 单趟统计与带宽瓶颈。 |
| [Scan 并行前缀和](https://dlog.com.cn/posts/cuda13/scan/) | 区分包含式与排除式扫描，对比 Hillis–Steele 和 Blelloch 的并行步数、总操作数。 |
| [GEMM 矩阵乘法与优化](https://dlog.com.cn/posts/cuda14/matmul/) | 比较朴素线程映射、共享内存分块、二维线程分工和双缓冲，关注输入 tile 的重复使用。 |
| [Conv 卷积原理与实现](https://dlog.com.cn/posts/cuda15/conv/) | 用朴素卷积、显式 im2col 与 implicit GEMM 对照张量布局和中间存储代价。 |
| [Attention 原理与模型结构](https://dlog.com.cn/posts/cuda16/attention/) | 从自注意力、多头、位置编码、残差和归一化解释 Transformer 的组成和后续演进。 |

## Triton 学习之路与 LeetGPU（5 篇）

| 原文 | 阅读要点 |
| --- | --- |
| [Triton 编程模型与开发流程](https://dlog.com.cn/posts/triton01/basic/) | 组织 Kernel、Host 封装、基准和注册，对比 CUDA 的线程映射和 Triton 的块级编程。 |
| [矩阵加法](https://dlog.com.cn/posts/leetgpu01/matrix_addition/) | 对比一维 Grid-Stride、向量化和二维索引，并在不同形状下理解性能差异。 |
| [矩阵拷贝](https://dlog.com.cn/posts/leetgpu02/matrix_copy/) | 通过纯拷贝观察读写带宽、索引映射和访存布局，适合作为其他轻量算子的基线。 |
| [颜色反转](https://dlog.com.cn/posts/leetgpu03/color_inversion/) | 从数据布局和切片语义进入图像算子实现，辨别 view 与实际复制并核对偏移。 |
| [规约与点积](https://dlog.com.cn/posts/leetgpu04/leet_reduce/) | 对比普通求和与乘后求和，用 CUDA、Triton、PyTorch 结果相互校验。 |

## 手撕算子进阶（2 篇）

| 原文 | 阅读要点 |
| --- | --- |
| [Efficient GEMM with TileLang](https://dlog.com.cn/posts/advanced-kernels/gemm/00-basic-gemm/) | 用 tile 分工、共享内存搬运、FP32 累加和流水级数构建基准。编译和分配移出计时，作者的首版在指定尺寸下慢于 PyTorch。 |
| [Mind the GEMM Gap](https://dlog.com.cn/posts/advanced-kernels/gemm/01-nsight-systems/) | 先看 Nsight Systems 时间线，再用 Nsight Compute 改 tile、线程与流水深度，说明测量口径和共享内存约束。 |

## 从零实现 vLLM（18 篇）

| 原文 | 阅读要点 |
| --- | --- |
| [推理框架完整项目目录](https://dlog.com.cn/posts/inference/catalog/) | 列出 V0–V5 各模块及公开章节范围，适合从单卡逐步阅读到多卡和 MoE。 |
| [推理引擎版本路线](https://dlog.com.cn/posts/offer01/vllm%E4%BB%8B%E7%BB%8D/) | 追踪六个版本依次加入哪些新能力，并了解项目尚未覆盖的方向。 |
| [大模型基础概述](https://dlog.com.cn/posts/offer02/%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B0/) | 从 Transformer 组件、预训练、后训练和推理，过渡到示例选用的 Qwen3。 |
| [V0 最小自回归推理](https://dlog.com.cn/posts/offer03/v0%E7%89%88%E6%9C%AC%E4%BB%8B%E7%BB%8D/) | 理解把新 token 接回输入的生成循环，以及反复处理历史序列带来的成本。 |
| [模型权重加载](https://dlog.com.cn/posts/offer04/%E6%9D%83%E9%87%8D%E5%8A%A0%E8%BD%BD/) | 通过 safetensors 流式遍历权重、按名称匹配并原地填入模型参数。 |
| [RMSNorm 实现](https://dlog.com.cn/posts/offer05/rmsnorm/) | 按特征维度计算均方根并缩放，注意中间计算精度和输出 dtype。 |
| [RoPE 位置编码](https://dlog.com.cn/posts/offer06/rotaryembedding/) | 按 token 位置旋转 Q/K，理解相对位置如何体现在点积中，并检查部分 head 维度旋转。 |
| [Attention 实现](https://dlog.com.cn/posts/offer07/attention%E5%AE%9E%E7%8E%B0/) | 沿 QKV 投影、RoPE 和前向传播看 GQA 怎样让多组查询共享更少的 KV 头。 |
| [Sampler 采样器](https://dlog.com.cn/posts/offer08/sampler/) | 跟踪贪心路径与温度、top-k、top-p 组合，理解 Engine 如何把采样参数交给模型输出。 |
| [激活函数与 SwiGLU](https://dlog.com.cn/posts/offer09/activation/) | 从 ReLU、SiLU 到 GLU，理解门控乘法由哪些张量组成。 |
| [Engine 推理引擎](https://dlog.com.cn/posts/offer10/engine/) | 串起权重和模型初始化、提示词编码、循环前向、采样和文本解码。 |
| [KV Cache 与分页管理设计](https://dlog.com.cn/posts/inference/v1/design/) | 分别看单个序列的逻辑页表、共享的物理页池和生命周期管理，将缓存容量与调度联系起来。 |
| [Continuous Batching 与 Chunked Prefill](https://dlog.com.cn/posts/inference/v2/design/) | 把批次更新粒度降到一步，给活跃 Decode 留预算，将长输入切成多轮以缓解互扰。 |
| [从标准 Attention 到 FlashAttention 与分页执行](https://dlog.com.cn/posts/inference/v3/attention/) | 把分块与在线 softmax、变长接口、Decode 直读分页 KV 及原生 GQA 放在同一执行链路中。 |
| [算子融合：RMSNorm、GEMM 与 SwiGLU](https://dlog.com.cn/posts/inference/v3/fusion/) | 对照残差与归一化融合、投影合并和门控融合，理解 custom op 如何声明原地修改。 |
| [ZOS 异步调度的实现与效果](https://dlog.com.cn/posts/inference/v3/zos/) | 在 GPU 执行当前轮时准备下一轮输入元数据，处理可能多执行一步时的输出截断和缓存回收。 |
| [单机硬件与 GPU 互联](https://dlog.com.cn/posts/inference/v4/interconnect/) | 按卡数、异构性、PCIe/NVLink 和 NUMA 分类，建立并行策略和硬件拓扑的对应。 |
| [MoE 概述：从条件计算到 Qwen3-MoE](https://dlog.com.cn/posts/inference/v5/moe/) | 从稠密 FFN 的成本过渡到稀疏路由，解释 top-k、专家负载、参数量和每 token 计算量。 |

## dzyy-training 分布式训练（4 篇）

| 原文 | 阅读要点 |
| --- | --- |
| [训练预算：算力、时间与费用](https://dlog.com.cn/posts/training/budget/overview/) | 用 GPU-hours 把训练规模、并发卡数、时间和单价放在同一张账本，以短试跑修正吞吐假设。 |
| [数据并行的前世今生](https://dlog.com.cn/posts/training/dp/theory/) | 从 Ring AllReduce、DDP 梯度桶与通信重叠追到 ZeRO 状态分片、FSDP 参数预取和 FSDP2 表示。 |
| [流水线并行：从 GPipe 到 1F1B 与 Zero Bubble](https://dlog.com.cn/posts/training/pp/theory/) | 围绕切层、微批、激活生命周期、权重一致性和气泡，比较 GPipe、1F1B、Zero Bubble 与 DualPipe。 |
| [4 卡真实性能对比：DP / TP / PP / CP](https://dlog.com.cn/posts/training/performance/four-gpu/) | 在同机、同负载、三次重复下对比吞吐、步时、峰值显存。约 7B 档的 DP、CP 换了具体策略，解读时应保留这一条件。 |

## 篇内参考资料

[参考论文与配套源码笔记](ai-infra-linked-sources.md) 补充 TileLang GEMM 的可访问脚本、OneFlow/CUB 原始实现资料、NanoFlow 与 SGLang 的异步调度来源，以及 DeepSeek-V3 的训练预算出处。

## 栏目入口

[手撕算子](https://dlog.com.cn/learn/operators/) · [推理框架](https://dlog.com.cn/learn/inference/) · [训练框架](https://dlog.com.cn/learn/training/) · [算子进阶](https://dlog.com.cn/learn/advanced-kernels/) · [面试面经](https://dlog.com.cn/interviews/) · [学习资料索引](https://dlog.com.cn/resources/)

面试栏目前提供专题入口与复盘建议，资料栏目另行整理外部学习资源。两者均未计入上面的 46 篇。

[返回双源阅读笔记](ai-infra-blog-notes.md) · [返回仓库资料索引](resources.md)
