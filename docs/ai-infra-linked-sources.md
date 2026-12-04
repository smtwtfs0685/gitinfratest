# AI Infra 篇内参考资料与源码笔记

本页补读 AIInfraGuide 路线中直接引用的论文、项目、教程与官方文档，并沿 dlog 的技术文章跟进可公开访问的配套源码。论文条目核对了原始发布页与可读摘要，源码条目以可访问的代码或官方发布说明为准。阅读日期为 2026-12-04。未把每份引用再引出的论文、整个框架文档站或未公开课程继续递归展开，也未复现原文实验。

[AIInfraGuide 路线原文](https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/) · [AIInfraGuide 逐章笔记](ai-infra-guide-chapter-notes.md) · [dlog 公开文章索引](dlog-reading-index.md)

## AIInfraGuide 引用的论文与技术文章

### 模型与训练

| 来源 | 读后要点 | 和实践的关系 |
| --- | --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | 原始 Transformer 以注意力和逐位置 FFN 取代循环序列处理，使用 Encoder–Decoder 结构。 | 区分原论文的三种注意力和常见 Decoder-only 模型的因果注意力。 |
| [Megatron-LM](https://arxiv.org/abs/1909.08053) | 沿 Transformer 层内矩阵维度切分，减少训练巨大模型时每设备需保存的状态。 | 成对阅读列切、激活与行切，确认在哪一步需要跨卡汇总中间结果。 |
| [ZeRO](https://arxiv.org/abs/1910.02054) | 通过分片消除数据并行副本中的优化器、梯度与参数冗余。 | 连同临时收集、激活和通信一起做账。只有常驻模型状态可按理想分片倍数缩小。 |
| [Ring Attention](https://arxiv.org/abs/2310.01889) | 把长序列分块，分布式环传 KV 块，并与局部注意力计算重叠。 | 观察环传数据量和时序，检查因果掩码是否导致各 rank 有效计算不均。 |
| [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) | 按序列分布数据，通过 All-to-All 改变序列与头维的分布，使设备可计算相应的完整序列 attention。 | 比较设备数、注意力头数与互联带宽，记录通信是否抵消显存收益。 |
| [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | 把专家细分并隔离部分共享专家，以促进专门化并控制共通知识的重复学习。 | 分开记录总参数、每 token 激活专家、各专家实际接收量。 |
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | MLA 使用潜在表示压缩 KV 缓存，同时结合稀疏专家模型。 | KV 字节账本取决于实现的缓存布局，不能直接套用普通 GQA 的头数公式。 |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | 报告组合了大规模 MoE、MLA、FP8 训练、MTP 与流水线等机制。 | 算预算时区分训练阶段与硬件。dlog 的 GPU-hours 算例能和技术报告互相核对。 |

### 高效注意力与推理系统

| 来源 | 读后要点 | 和实践的关系 |
| --- | --- | --- |
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) | 用运行中的最大值和指数和在线更新 Softmax 的归一化量，减少读写。 | 各个 tile 合并时要按照全局最大值的变化校正之前的数值。 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | 在片上做分块、在线归一化与累加，避免写出完整注意力分数，并在反向重算需要的部分。 | 稠密计算的 Q/K 对仍然存在，速度与显存优势要从 IO 和中间物化解释。 |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) | 改善跨块和块内分工，减少非矩阵乘操作和不必要的共享内存通信。 | 留意小批长序列中按序列维增加并行，以及 Warp 负责的 Q/K 范围。 |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) | 利用 Hopper 的异步执行与数据搬运，让计算阶段更好地重叠，并探索低精度执行。 | 与 V2 对比时核对 GPU 架构、精度、形状与热身口径。 |
| [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | Decode 的查询长度短，可沿历史 KV 分块并行处理，之后合并带尺度的部分结果。 | 用长上下文、短查询对照普通后端，分开观察 kernel 时间与整轮生成。 |
| [FlashInfer](https://arxiv.org/abs/2501.01005) | 针对服务负载提供可组合的 KV 格式与可定制注意力实现，并考虑动态工作负载的调度。 | 比较后端要先固定 KV 布局、数据类型和实际请求形状。 |
| [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) | 把调度从请求级降到迭代级，并选择哪些操作能批处理。 | 用一条短请求和一条长请求追踪批次如何重组；调度收益不等同于某个 kernel 的加速。 |
| [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) | 将 KV 分成有固定大小的块，按需分配并在可用情况下共享以改善并发容量。 | 追逻辑块表、物理页和最后一块的碎片，再做不同上下文长度的对照。 |
| [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) | 用 RadixAttention 组织可复用前缀，同时提供面向多轮和结构化控制流的执行方式。 | 压测需要记录共享前缀比例；相同请求数可能有完全不同的 Prefill 成本。 |
| [DistServe](https://arxiv.org/abs/2401.09670) | 分离 Prefill 与 Decode 后，分别选并行与放置，以满足延迟目标的有效吞吐评价系统。 | 基线应保留相同卡数、并发和 SLO，另外记录跨实例传 KV 的网络与等待。 |
| [Splitwise](https://arxiv.org/abs/2311.18677) | 输入处理和逐 token 生成的计算、带宽与功耗不同，可分池并采用不同硬件配比。 | 从两阶段每卡容量推初始配比，再用峰值负载测试队列、跨池带宽与成本。 |
| [LLM Serving Survey](https://arxiv.org/abs/2312.15234) | 从算法到系统归纳 LLM 推理的计算、显存、调度和服务挑战。 | 可用来查漏补缺，把读到的技术放回关注的层次和瓶颈。 |

**原链接勘误**　路线把 FlashAttention-3 写成 arXiv:2407.08691，该编号实际对应 ElasticAST。上面已使用 FlashAttention-3 的正确原始发布页。 [误链指向的 ElasticAST](https://arxiv.org/abs/2407.08691)

### 量化与投机解码

| 来源 | 读后要点 | 和实践的关系 |
| --- | --- | --- |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | 对输入特征与对应权重做等价反向缩放，将难量化的激活离群程度部分迁移给权重。 | 定量检查 W8A8 的校准集、缩放粒度与硬件有效内核。 |
| [GPTQ](https://arxiv.org/abs/2210.17323) | 用近似二阶信息进行逐块权重量化，再补偿前面量化带来的误差。 | 比较校准时间、误差和实际服务 kernel，保留检查点格式。 |
| [AWQ](https://arxiv.org/abs/2306.00978) | 根据激活判断哪些权重通道对输出更敏感，用缩放保护这些通道。 | 同时看精度和吞吐，尤其把小 batch 与高并发场景分开。 |
| [KIVI](https://arxiv.org/abs/2402.02750) | 按不同统计特性处理 Key 和 Value，以 2-bit 量化减少缓存占用。 | 还要考虑未凑齐块的尾部、scale 元数据和反量化路径。 |
| [Leviathan 等的 Speculative Decoding](https://arxiv.org/abs/2211.17192) · [Chen 等的 Speculative Sampling](https://arxiv.org/abs/2302.01318) | 小模型提出候选，大模型并行打分，并通过拒绝和分布修正保留目标采样分布。 | 正确性关注接受规则；加速关注每轮完整成本与预期提交长度。两篇研究提供不同的实验设置。 |
| [Medusa](https://arxiv.org/abs/2401.10774) | 在同一模型上增加多步预测头，并以树状方式并行检验多条候选路径。 | 区分候选构树与验证规则；接受率还要结合树的深度、宽度和验证成本。 |
| [EAGLE-2](https://arxiv.org/abs/2406.16858) | 用候选置信度调整 draft 树，避免固定树在不同上下文分配同样的预算。 | 记录不同请求和并发下的平均接受长度与 draft 成本。 |
| [EAGLE-3](https://arxiv.org/abs/2503.01840) | 融合 Target 的多层特征并在训练阶段模拟推理时的条件，提高 draft 的能力。 | 复现要同时核对 Target、draft 检查点、精度和后端接口。 |
| [Block Verification](https://arxiv.org/abs/2403.10444) | 在保留目标分布的设定下，以块为单位改进候选验证。 | 比较 token 级和 block 级验证时要控制相同 draft、输入和采样设置。 |

## 教程、项目与官方手册

| 来源 | 对应内容 |
| --- | --- |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · [3Blue1Brown 线性代数](https://www.3blue1brown.com/topics/linear-algebra) | 先建立向量变换、矩阵乘和注意力数据流的直觉，再回到课程的张量形状与参数账本。 |
| [Karpathy 的 GPT 实作课程](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [MIT Missing Semester](https://missing.csail.mit.edu/) | 前者的公开页面和课程介绍对应从字符或 token 数据到 Decoder 的实作，后者整理 shell、工具、调试和版本控制。视频正文未全量转录。 |
| [CUDA 手撕算子练习仓库](https://github.com/kkcocoa/cuda-operator-interview) · [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) | 练习站旧入口没能直接打开，补用公开仓库。CUDA 手册从模型、内存和设备语义核对各实现。 |
| [NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/) · [PyTorch DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) · [PyTorch FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) | 分别核对通信原语与进程组、梯度同步、参数分片。FSDP2 的当前教程不能直接套用旧版 FSDP1 的入口和状态语义。 |
| [PyTorch 60 Minute Blitz](https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) · [DeepSpeed 文档](https://www.deepspeed.ai/) · [DeepSpeed 项目](https://github.com/deepspeedai/DeepSpeed) · [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 分别用于最小训练循环、ZeRO 配置及模型并行实现。先固定课程对应版本，再载入同样的模型和数据检查步时及显存。 |
| [Triton 项目](https://github.com/triton-lang/triton) · [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/) · [FlashAttention 项目](https://github.com/Dao-AILab/flash-attention) · [FlashInfer 项目](https://github.com/flashinfer-ai/flashinfer) | 从向量加法、融合 Softmax 和矩阵乘入手，再核对变长序列、KV 布局和后端支持条件。 |
| [vLLM 项目](https://github.com/vllm-project/vllm) · [vLLM 文档](https://docs.vllm.ai/) · [SGLang 项目](https://github.com/sgl-project/sglang) | 关注分别可核验的引擎概念、运行参数、并行机制与版本。共享前缀比例、混合序列长度与 KV cache 容量应是基准的显式变量。 |
| [TensorRT-LLM 项目](https://github.com/NVIDIA/TensorRT-LLM) · [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/) | 查量化、硬件与部署后端的对应矩阵，再判断是否适合作为与 vLLM/SGLang 对照的服务版本。 |
| [NVIDIA 深度学习性能指南](https://docs.nvidia.com/deeplearning/performance/) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) | 用全链路时间线找到等待，再用 kernel 计数器验证资源假设。标准 GPU profile 和无 profiler 的压测数字需要采用不同口径。 |
| [MLPerf Datacenter Inference](https://mlcommons.org/benchmarks/inference-datacenter/) · [AIPerf 项目](https://github.com/ai-dynamo/aiperf) · [GenAI-Perf 官方说明](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) · [AIPerf 迁移说明](https://docs.nvidia.com/aiperf/dev/getting-started/migrating-from-gen-ai-perf) | MLPerf 比结果前要固定场景和规则。生成式压测迁移工具时要核对 reasoning token 的统计：同名 TTFT 可能和旧口径不同。 |

## dlog 篇内技术链接走读

### TileLang GEMM 的代码与性能测量

原文的两个公开示例已移到项目中各自的目录下。当前 `gemm.py` 编译指定 M/N/K 的 kernel，由 Block 负责输出 tile，沿 K 切块向共享内存搬运 A/B，用 FP32 累加，最后写回 FP16。对照 PyTorch 使用相同输入与输出缓冲，先做误差核对，再做事件计时的 p10/中位数/p90。第二个脚本用 CUDA profiler 区间和 NVTX 标注区分两种实现，便于在时间线精准找调用。 [代码目录](https://github.com/ZiyuanDu/dzyy-Profiler/tree/main/01-GEMM) · [基础 GEMM](https://github.com/ZiyuanDu/dzyy-Profiler/blob/main/01-GEMM/00-basic-gemm/gemm.py) · [Profiling 脚本](https://github.com/ZiyuanDu/dzyy-Profiler/blob/main/01-GEMM/01-profiling/profile_gemm.py) · [TileLang v0.1.13 计时实现](https://github.com/tile-ai/tilelang/blob/v0.1.13/tilelang/profiler/bench.py)

原文以 RTX 4070 SUPER 上的方阵为起点，先区分系统时间线和单核统计，随后调整 tile、线程与流水深度。增加流水缓冲能提前加载，但也会增加共享内存开销。读报告时建议拆成正确性、基准计时和 profiler 诊断三个记录，比较时固定 M/N/K、dtype、误差容差、是否清 L2、时钟条件及计时边界。 [性能分析原文](https://dlog.com.cn/posts/advanced-kernels/gemm/01-nsight-systems/)

### OneFlow 逐元素内核、CUB 归约与题目之间的关系

OneFlow 当前头文件先依数据类型计算 pack 宽度，再按地址对齐选择可用路径。编译期检测 functor 是否支持 `Apply2`，适合时成对处理元素，尾部和无法配齐的部分仍需要正确处理。这样可从数学函数、数据布局和分派三个位置理解性能。手写练习可把偶数、奇数和非对齐输入作为不同测试，先证明执行的是正确分支，再谈带宽。 [OneFlow 文章](https://dlog.com.cn/posts/cuda07/one_flow/) · [elementwise.cuh](https://github.com/Oneflow-Inc/oneflow/blob/master/oneflow/core/cuda/elementwise.cuh)

CUB 文档把归约原语按 Thread、Warp、Block、Device 层组织。Warp 内交换与 Block 内共享内存同步是不同阶段，跨 Block 则需要设备级调度和合并。dlog 的通用 Reduce 篇适合先做最小实现，CUB 篇适合追选用的模板参数，点积练习检验能否把乘法和归约组合成一条数据流。 [CUB 源码解析](https://dlog.com.cn/posts/cuda09/cub/) · [CCCL 官方 CUB 文档](https://nvidia.github.io/cccl/unstable/cub/index.html) · [规约与点积练习](https://dlog.com.cn/posts/leetgpu04/leet_reduce/)

### NanoFlow、SGLang 和 DeepInfer 的异步调度

NanoFlow 在当前 GPU 工作未结束时提前在 CPU 上组下一批，SGLang 的实现用 future ID 代表还未读回的输出 token，并给设备端留下映射。DeepInfer 的公开 worker 是观察动态 batch、采样结果与下一轮准备逻辑的入口。dlog 教学版本固定了比较时的行序和每轮生成形态，因而能更清楚地看到提交提前一轮后的代价。 [NanoFlow](https://arxiv.org/abs/2408.12757) · [SGLang v0.4 发布说明](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) · [SGLang 历史 Scheduler](https://github.com/sgl-project/sglang/blob/85e1a6f3aa5a2288ca85fe3fe922c733b6533fa7/python/sglang/srt/managers/scheduler.py) · [DeepInfer Worker](https://github.com/deepseek-ai/DeepInfer/blob/553741557a57df44a46fb3ab72b6aafeaf945337/deepinfer/worker/worker.py)

读到 EOS 时，上一次提前提交可能还会访问属于该请求的页。要先截断输出，等待 GPU 完成在途访问，再把页放回池。对比试跑应分别核对固定批次的逐 token 输出、动态组批的极近 logits 情况和内核时间；作者记录过动态形状下一个 FP16 刻度导致贪心分叉的案例，不能只比较平均速度。 [dlog ZOS 文章](https://dlog.com.cn/posts/inference/v3/zos/)

### 训练预算与四卡对照怎样复核

作者以 DeepSeek-V3 报告中的预训练规模和每万亿 token 的 H800 GPU-hours 建预算，再换算卡数、理想时长和单价。自己的任务应从稳定阶段实测 token/s，并把重启、评估、检查点和硬件利用率作为额外项。线性外推成立的前提是模型、数据和有效效率保持可比。 [训练预算原文](https://dlog.com.cn/posts/training/budget/overview/) · [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)

四卡文章固定每步 32,768 token 并做三次重复，却仍需在 7B 档用 FSDP2 和 CP×TP 替代无法容纳完整状态的版本。再读 [数据并行](https://dlog.com.cn/posts/training/dp/theory/) 与 [流水线并行](https://dlog.com.cn/posts/training/pp/theory/) 时，可从每轮通信对象和阶段激活解释排序，但作者的名次仅适用于文内设备、模型、精度、候选和负载。复现时将「同硬件的最优可跑方案」与「单因素切换」作为两类实验来写。 [四卡基准原文](https://dlog.com.cn/posts/training/performance/four-gpu/)

[返回双源阅读笔记](ai-infra-blog-notes.md) · [返回资料索引](resources.md)
