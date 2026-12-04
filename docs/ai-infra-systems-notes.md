# AI Infra 系统详解与复习笔记

学习这组资料时，可以围绕三个问题推进。第一，计算由谁执行，数据放在哪里。第二，请求或训练步骤怎么等待、并行和通信。第三，优化改变了哪个指标，代价又落到了哪里。AIInfraGuide 提供学习顺序，dlog 展开实现与测量过程，InfraTech 把框架组件、模型结构和工程案例放到一起。本文用同一套账本串起它们，随后给出可检查的练习。 [AIInfraGuide 与 dlog 阅读笔记](ai-infra-blog-notes.md) · [InfraTech 逐篇笔记](infratech-linked-reading.md)

- **适合阶段**　会读 Python 或 PyTorch，希望开始学习 GPU、分布式训练或推理系统。
- **前置知识**　矩阵乘、张量形状和基本 Linux 命令。有了这些就可以做本页的纸笔和 CPU 验算。
- **阅读范围**　使用已取得的文章正文、仓库文件及公开原始资料。文中的数值算例用于教学，列明了假设。引用作者的性能结果时保留其设备和负载条件。本站外部 GPU 基准没有在本仓库复跑。资料核对于 2026-12-04。

## 1. 模型的数据流如何决定系统成本

一次 Decoder-only 生成先把输入映射成 token ID，再查 Embedding。每层进行归一化、QKV 投影、因果注意力和 FFN，最终由 LM Head 输出 logits，采样器选出下一 token。Attention 需要历史信息，FFN 对各 token 独立进行变换。这个区别解释了为什么 Attention 的 KV cache 会随上下文增长，而优化 FFN 往往要看 GEMM、算子融合和专家路由。 [AIInfraGuide Transformer 章节](ai-infra-guide-chapter-notes.md) · [dlog Attention 与 Engine 文章](dlog-reading-index.md)

- **Prefill** 在同一轮处理一批输入 token，产生各层 K/V，通常有较大的矩阵乘形状。假如输入极长，注意力、读写与排队也会成为瓶颈。首 token 可以在最后一段 Prefill 完成后采样出来。
- **Decode** 在常规自回归路径中，每条序列每轮处理上一步生成的一个 token，读取历史 K/V，并预测下一 token。小 batch 常受权重和缓存的搬运限制，高并发时形状与算术强度会变，需要测量。
- **MHA、GQA 与 MLA** 决定每层实际存什么。GQA 让多组 Q 共享数量更少的 KV 头；MLA 可能保存压缩后的潜在分量和位置相关分量。DeepSeek 的 DSA 则引入稀疏选择，要另外考虑索引器与稀疏读取开销。估算时从模型和后端的真实缓存形状出发。 [FlashMLA 实现](https://github.com/deepseek-ai/FlashMLA) · [DeepSeek-V3.2-Exp 模型说明](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/a678d82902a8da587f29fd3f3ad22dd35b522ed5/README.md)

## 2. 算子优化从正确性做到瓶颈定位

先写一个能对照的参考实现，再挑一个能解释的变量。向量加法适合练连续访存和尾部掩码，Reduce 用来练 Block/Warp 间的数据交换，GEMM 用来练同一个输入 tile 在共享内存与寄存器中的复用。一个更快的实现仍要在非整除形状、不同 dtype 和约定容差下通过对照。dlog 的 TileLang GEMM 首版在作者所测尺寸上慢于 PyTorch，这为后续分析 tile 数、线程数和流水级数提供了基线。 [dlog GEMM 基础](https://dlog.com.cn/posts/advanced-kernels/gemm/00-basic-gemm/) · [性能分析续篇](https://dlog.com.cn/posts/advanced-kernels/gemm/01-nsight-systems/)

Softmax 的难点是按整行归一化。先减去行最大值可以避免指数溢出。按块计算时，每块保存最大值 $m_i$ 和以它为基准的指数和 $s_i$。全行取最大值 $m$，再合并各块的 $s_i e^{m_i-m}$。Attention 还要对各块的加权 V 累加值做同样的缩放，再除以全行归一化量。这样每个块在片上完成计算，避免物化完整分数矩阵，稠密 attention 的计算对数仍随序列长度平方增长。Flash-Decoding 把这一思路用于历史 KV 的并行读取与汇总。 [Online Softmax 原论文](https://arxiv.org/abs/1805.02867) · [FlashAttention 原论文](https://arxiv.org/abs/2205.14135) · [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)

| 观察到的现象 | 先核对什么 | 值得做的对照 |
| --- | --- | --- |
| CPU 调用之间的 GPU 空档很长 | 时间线里的提交、同步和数据复制 | 同一负载分开记录 CPU 端到端耗时与 GPU 事件耗时。 |
| GPU kernel 持续运行，内存吞吐高 | 全局访存、数据复用、读写字节数和输入布局 | 保持 shape、dtype 不变，对照合并访存、向量访问或融合。 |
| GEMM 提高流水级数后反而变慢 | 每个 Block 的共享内存、寄存器、可驻留 Block 和尾部波次 | 固定 tile 与线程数，只扫流水级数，再做下一组变量对照。 |
| 显存用量与张量大小对不上 | 活跃张量字节、分配器保留字节、框架外分配 | 分别记录 allocated、reserved 与设备总占用，必要时用 snapshot 看分配事件。 |

系统级时间线用 Nsight Systems，单个 kernel 的硬件计数用 Nsight Compute。PyTorch 内部可以先用 profiler 看操作和形状，再缩小到具体 kernel。PyTorch 的 memory snapshot 主要反映它的分配器，CUDA 库或其他进程可能还有额外消耗。 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [PyTorch CUDA 显存分析](https://docs.pytorch.org/docs/main/torch_cuda_memory)

## 3. 训练显存和通信如何一起算

训练显存要分别列模型参数、梯度、优化器状态、激活、通信缓冲与算子工作区。以 **7B 参数、每参数 2 B 模型权重、2 B 梯度、4 B FP32 主权重和 8 B Adam 两个矩**为示意，常驻模型状态约 112 GB。此处 GB 用十进制，假设四个数据并行 rank 平均分片。实际训练峰值还会受到 dtype、激活、通信或临时 all-gather 影响。 [ZeRO 原论文](https://arxiv.org/abs/1910.02054) · [PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

| 策略 | 本例每 rank 的常驻状态 | 运行时需要观察的动作 |
| --- | ---: | --- |
| DDP | 112 GB | 各 rank 各自保留模型状态，通过梯度 bucket 做 AllReduce。 |
| ZeRO-1 | 49 GB | 分片优化器状态，核对分片更新后参数如何对齐。 |
| ZeRO-2 | 38.5 GB | 额外分片梯度，观察归约分发与临时梯度桶。 |
| ZeRO-3 | 28 GB | 再分片模型参数，检查计算前收集参数的时机及显存峰值。 |

FSDP2 用参数分片降低常驻显存，计算时 AllGather，反向把梯度 ReduceScatter，然后各自更新分片。TP 更像把一层矩阵拆给多卡，依赖每层的频繁通信；PP 把整层分给不同 stage，主要传相邻 stage 的激活，需要用微批控制气泡。CP 拆长序列，EP 让 token 通过路由发给专家。设置并行度前先标出设备互联，测通信大小和次数，再根据瓶颈做选择。 [DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) · [Megatron-LM](https://arxiv.org/abs/1909.08053) · [Ring Attention](https://arxiv.org/abs/2310.01889)

dlog 的四卡案例用 4×H100 PCIe、Qwen3 三个规模，每步固定 32,768 token，并做了三次重复。作者的候选中，选中的 PP 在三个规模吞吐最高。约 7B 的 DP 和 CP 分别采用 FSDP2 和 CP×TP，部分组合开启重算或调整优化器状态精度。因此这张表可以回答「这台机器上哪些可跑配置表现最好」。要单独衡量某个并行维度，应另外设计一个尽量只改该变量的基线。 [四卡性能报告](https://dlog.com.cn/posts/training/performance/four-gpu/)

## 4. 推理引擎怎样安排请求和显存

在一次迭代里，Scheduler 根据请求状态、Token 预算和 KV 池余量决定工作集合，Block Manager 建立和维护块表，Runner 把位置、序列长度和页表交给后端，完成前向、采样和状态更新。完成或取消时才会让不再被使用的块进入可复用状态，异步在途访问还需要等到相应工作完成。下面的算例按一个引擎预留的 KV 池计算，不代表进程显存会按请求逐笔向驱动重新申请。 [Nano-vLLM 原文](https://zhuanlan.zhihu.com/p/2008285806222132143) · [dlog 异步调度](https://dlog.com.cn/posts/inference/v3/zos/) · [PagedAttention 原论文](https://arxiv.org/abs/2309.06180)

对于 32 层、8 个 KV 头、头维 128、BF16 的普通 GQA 布局，把所有层的 K/V 计入后，每 token 是 `2 × 32 × 8 × 128 × 2 = 128 KiB`。若逻辑块为 16 token，每块合计 2 MiB。4096 token 需要 256 块，即 512 MiB；4097 token 需要 257 块，即 514 MiB，其中包含最后一块的未用位置。假设恰有 2 GiB 可分给这类块，理论上有 1024 块。实际并发还受权重、工作区、并行布局、调度预算和活跃输出长度影响。 [KV cache 入门算例](getting-started.md) · [vLLM 缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)

| 机制 | 作用对象与收益 | 压测时怎样验证 |
| --- | --- | --- |
| PagedAttention | 用逻辑到物理的块表分配与读取 KV，允许请求按块长大，也保留末块余量。 | 记录 KV 池、活跃序列数、总 token、缓存占用和抢占次数。 |
| 前缀缓存 | vLLM V1 用包含父哈希和当前 token 块的键复用完整块，SGLang 的论文使用 RadixAttention 组织前缀。 | 匹配输入 token 前缀，分别测冷启动、低复用和高复用，记录命中 token 数与 TTFT。 |
| 连续批处理 | 每轮都可以让完成请求退出，给新请求分配位置。 | 用长短输出混合流量观察短请求等待和 GPU 空闲时间。 |
| Chunked Prefill | 长输入在多轮推进，与 Decode 分享迭代预算。支持该特性的 vLLM V1 调度先安排 Decode，再用剩余预算安排 Prefill。 | 固定请求和到达率，只扫 Token 预算，同时观察 TTFT 与 ITL/TPOT 分位数。 |
| CUDA Graph 与异步调度 | Graph 减少适合捕获的路径中的重复提交开销。异步调度把输入准备与 GPU 执行重叠，需要处理 EOS、批次变化和回收时序。 | 记录配置版本与捕获范围，检查边界请求、输出以及 GPU 空档。 |

「前缀缓存零开销」是 InfraTech 对特定实现与试验的表述，阅读时应理解为其零命中时观测到的近似表现。vLLM 官方资料说明了预分配对象池、引用计数和空闲链表如何降低管理成本，部署仍应实测。 [InfraTech 原文](https://zhuanlan.zhihu.com/p/1896927732027335111) · [vLLM 前缀缓存](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [SGLang 论文](https://arxiv.org/abs/2312.07104) · [vLLM 性能调优](https://docs.vllm.ai/en/stable/configuration/optimization/)

## 5. 量化、投机解码和 P/D 分离怎么选

| 症状或目标 | 可试方案 | 要同时检查的代价 |
| --- | --- | --- |
| 权重占比高，剩余页池小 | 用受支持的 Weight-only 或权重/激活量化做同模型对照。 | 检查点格式、硬件内核、反量化、质量与 batch 对收益的影响。 |
| 长上下文或并发把 KV 池打满 | 评估 KV 量化或前缀复用，长意图相同时分别测冷、热缓存。 | 缩放数据、显存块粒度、校准误差和 attention 后端支持。 |
| 单 token 解码慢且存在算力余量 | 用小 draft、N-gram 或模型自带的候选模块做投机对照。 | 记整轮耗时、实际提交长度、接受率和质量，并观察高并发时是否还有余量。 |
| 长 Prefill 与短响应争资源，P95/P99 有毛刺 | 先看排队、Token 预算与混合流量，再评估 Prefill/Decode 解耦。 | 跨池 KV 传输、P/D 配比、同 SLO 的有效吞吐与容量利用。 |

经典投机解码的分布保证取决于验证和修正采样规则。性能要看每轮完整成本。举例，基线 10 ms/token，投机整轮 24 ms，平均提交 3 token 时约为 8 ms/token；如果同样一轮只能提交 2 token，就变成 12 ms/token。这个算例说明记录候选命中率之后，还要看最终提交长度与总耗时。 [投机解码原论文](https://arxiv.org/abs/2211.17192) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [KIVI](https://arxiv.org/abs/2402.02750)

P/D 解耦使两阶段可以选择独立并行度和实例数，也需要跨池传递 KV。如果一个请求要发送 512 MiB，实际有效带宽为 25 GiB/s，仅按字节除以带宽就是 20 ms，还要计入启动、排队、转换和可能的重叠。DistServe 的比较重点是满足延迟目标的 goodput，而 vLLM 文档也将独立调优和控制尾延迟作为用途。报告应明确分母是总时间还是 GPU 数量，以及 TTFT、TPOT 或端到端门槛。 [DistServe 论文](https://arxiv.org/abs/2401.09670) · [vLLM 解耦部署说明](https://docs.vllm.ai/en/stable/features/disagg_prefill/) · [InfraTech KV 传输案例](https://zhuanlan.zhihu.com/p/1946608360259577576)

### 一张推理基准表该包含什么

| 字段 | 记录内容 |
| --- | --- |
| 请求形状 | 输入、输出长度分布，固定随机种子或样本集，前缀复用比例，warmup 是否计入。 |
| 服务配置 | 模型、硬件、精度、框架版本、并行度、并发或到达率、批处理预算。 |
| 延迟及吞吐 | TTFT 的 P50/P95/P99、ITL 分布或请求 TPOT、请求率、输出 token/s、错误率。 |
| 资源与 SLO | 峰值显存、活跃与等待数、缓存使用率、抢占，满足同一阈值的请求率。 |

TTFT 是从发请求到收到第一个流式输出的时间。ITL 是相邻输出事件的间隔，TPOT 常按单请求在首 token 之后的平均耗时计算。把三者放在同一张表，能区分排队、持续生成和偶发顿挫；如果服务把多个 token 合成一次流式事件，按工具实际口径解释。 [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)

## 6. 强化学习基础设施怎么追一次迭代

最小链路是 rollout 按当前策略生成轨迹，训练端计算奖励或优势并更新权重，再把新权重同步给下一轮 rollout。共卡时要安排何时卸载训练状态、唤醒推理、加载权重，以及何时重建缓存。异步或分卡部署还要跟踪权重版本、同步方式与轮次，这决定新样本是否用预期策略生成。InfraTech 的示例将权重元数据与 IPC 句柄分批传给推理端，多卡实现还要对训练分片、设备标识和推理参数命名。 [训练推理切换练习](https://github.com/CalvinXKY/InfraTech/blob/main/rl/training_infer_colocate.ipynb) · [权重同步实践](https://zhuanlan.zhihu.com/p/2044116178860298908)

MoE 还有一层问题。相同 token 在两个引擎可能因数值、实现或路由差异选中不同专家，放大概率比差异。R3 在 rollout 记录路由并在训练侧回放，以减少这类差异。分析时分别记录路由吻合、log probability 差异、单步时间与训练表现，避免将速度变化归因到尚未单独对照的组件。 [R3 原论文](https://arxiv.org/abs/2510.11370) · [InfraTech R3 验证](https://zhuanlan.zhihu.com/p/2052417693177864733)

## 7. 从哪里开始验证

1. **只有 CPU**　跑 [使用说明](getting-started.md) 的 KV cache 例子，再按本页把 4096 与 4097 token 换算为页数。给两条有相同前缀的请求画逻辑块表、物理块与引用关系。
2. **有一张 GPU**　从 [实验清单](labs.md) 的 Lab 01 或 Lab 04 任选一个。算子方向交出正确性对照和一次 profile；服务方向固定输入，画 TTFT、TPOT 与吞吐并评估一个改动。
3. **有多卡**　做 Lab 02 的 DDP/FSDP2 对照，或同模型同负载的并行推理。先交显存与通信估算，再解释峰值、步时与中间缓存为何偏离估算。
4. **写结论**　留下模型、硬件、版本、配置、命令、指标与原始结果。把事实、假设和下一步实验分别写清楚。

[返回使用说明](getting-started.md) · [资料索引](resources.md) · [论文与源码笔记](ai-infra-linked-sources.md) · [InfraTech 篇内链接与覆盖范围](infratech-linked-reading.md)
