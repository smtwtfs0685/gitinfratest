# AI Infra 学习路线与 dlog 阅读笔记

AIInfraGuide 给出从模型基础到生产部署的知识顺序和验收题。杜子源的 dlog 则用可追踪的实现过程补足两条实践线：手写算子时怎样改变访存与并行，搭建推理和训练框架时怎样管理数据、执行和通信。

- **适合阶段**　有编程基础，准备选修算子、训练或推理方向的学习者。
- **前置知识**　Python、基本 Linux 命令、矩阵乘法和 PyTorch 张量操作。写 CUDA 示例前补 C/C++ 的指针、编译和链接基础。
- **阅读范围**　覆盖 AIInfraGuide 路线及四个模块的 107 个公开页面、路线直接引用的论文和工具，以及 dlog 首页、主要栏目、46 篇公开文章和精选配套源码。对论文、项目与官方手册采用原始发布页、摘要或相关章节的阅读口径。第二站的非公开内容及二级外链不计入覆盖范围。资料核对于 2026-12-04。
- **实践材料**　路线文章提供练习题和原始资料索引，dlog 的算子文章包含示例代码，部分进阶文章还附基准或代码入口。本笔记整理资料，未运行算子或复现多卡基准。

[AIInfraGuide 原文](https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/) · [dlog 首页](https://dlog.com.cn/) · [公开文章归档](https://dlog.com.cn/archive/) · [46 篇逐篇阅读索引](dlog-reading-index.md)

## 篇内链接扩展阅读

- [AIInfraGuide 逐章笔记](ai-infra-guide-chapter-notes.md) 覆盖前置基础、CUDA、分布式训练和推理优化四个模块的 107 个页面，区分 75 篇专题正文与 32 个导读或提纲。
- [参考论文与配套源码笔记](ai-infra-linked-sources.md) 说明路线直接引用的论文、项目、教程和官方文档，并走读 dlog 的 GEMM、OneFlow/CUB、异步调度与训练参考资料。

## AIInfraGuide 的层次与验收标准

| 层次 | 要解决的问题 | 可交付的验收结果 |
| --- | --- | --- |
| 前置知识 | 看懂 Transformer 张量形状、PyTorch 训练和 GPU 通信。Python 与 Linux 用于实现和调试，C/C++ 用于阅读底层代码，线性代数和概率用于推导。 | 标注一个 Pre-Norm Decoder Block 的张量形状，给定配置估算参数量，独立写训练循环，能读懂 GPU 拓扑并画出 AllReduce、AllGather、ReduceScatter 的数据流。 |
| CUDA 与算子优化 | 从 Grid、Block、Warp 和寄存器、共享内存、HBM 入手，理解合并访存、Bank Conflict 与 Occupancy。用 Reduce、GEMM、Softmax 和 Attention 练习数据复用、归约与融合，再接触 Triton 和编译器。 | 对比朴素 Reduce、共享内存树形归约和 Warp Shuffle。用带 padding 的转置验证 Bank Conflict，给 GEMM 建参考基线，再用性能分析工具区分启动间隙、带宽限制和计算瓶颈。 |
| 分布式训练 | 从 DDP 的梯度同步，过渡到 ZeRO/FSDP 的状态分片，以及 TP、PP、SP、CP、EP 对模型、序列和专家的切分。硬件拓扑决定不同通信的实际开销。 | 先做参数、梯度、优化器状态和激活的显存账本，再把单卡脚本改成 DDP。能解释每种并行策略传输的数据、发生时机和适合的互联条件。 |
| 推理与部署 | 理解自回归生成、KV cache、请求调度和分布式服务，结合量化、投机解码和 Prefill/Decode 解耦解决明确的问题。 | 固定模型、并发和输入输出长度，报告 TTFT、TPOT、吞吐和峰值显存，比较优化前后的分位数。涉及多卡或生产上线时再补互联、可观测性和容量规划。 |

两类显存账本可以串起训练和推理。训练要分别估算权重、梯度、优化器状态、激活及临时工作区。ZeRO 的三个阶段依次纳入优化器状态、梯度和参数分片。全分片降低常驻状态，但计算时收集参数会增加通信和临时显存。激活重算把部分保存成本移到反向计算。推理要区分权重与 KV cache，缓存容量还受层数、KV 头数、头维度、数据类型和在途 token 总量影响。

### 推理部分的八条主线

| 主题 | 阅读要点与验证方式 |
| --- | --- |
| 推理基础 | Prefill 消化输入并构建缓存，Decode 逐步追加 token。首 token 延迟（TTFT）体现排队和输入处理，每输出 token 时间（TPOT）反映持续生成速度。 |
| 引擎实现 | PagedAttention 关联逻辑序列和物理页，连续批处理按生成步骤重新组织请求，前缀缓存复用匹配的已算部分，Chunked Prefill 通过拆分长输入控制每轮工作量。可以跟踪一条请求的页表、调度和回收。 |
| 量化 | W8A8、仅权重 INT4 和 KV cache 量化节省的对象不同。比较时记录 GPU、内核、batch、显存和输出质量，单凭位数无法预测速度。 |
| 投机解码 | 由 draft 产生候选，target 并行验证。经典算法借助拒绝采样及修正步骤保证目标分布。测候选接受率和端到端 TPOT，并将 draft 计算开销计入。 |
| Prefill/Decode 解耦 | 分池执行能减轻相互干扰，也会引入 KV 传输、排队和资源配比问题。比较同一 SLO 下达标的有效吞吐（goodput），同时记录网络与缓存开销。 |
| 性能分析 | 先固定负载做可复现基线，再用服务端延迟分布找异常，进一步用时间线定位等待，用算子指标判断瓶颈。一次只改变一个变量并记录配置。 |
| 分布式与生产 | 根据容量和通信成本组合 TP、PP、DP、EP。生产侧关注队列、缓存压力与服务延迟，并结合容器编排、监控、扩缩容和端侧运行时的不同约束。 |
| 按症状选优化 | TTFT 偏高先分离排队和 Prefill 耗时，TPOT 偏高查 KV/权重读取与组批，OOM 先核算权重与缓存，尾延迟失控则对比纯 Decode 与混合流量。 |

文章末尾建议先打通各层基础，再根据岗位选择一个专项，最后进入集群实践。可以把它拆成三个可检查阶段：先用小模型跑通训练和推理，接着用原论文与代码追一个机制，最后建立可复现的性能基线和回归流程。路线文中的时间跨度、硬件数字和压测阈值都是实例或建议，验收时应根据自己的负载和设备设定。参考资料按论文、教程、工具和官方文档组织，其中 FlashAttention、ZeRO、vLLM 和 DistServe 原论文适合用来核对算法和实验假设。 [路线原文与参考资料](https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/)

## dlog 的三条实践线

### 算子从正确性走向性能

算子系列先用矩阵加法、拷贝和颜色反转讲清线程映射、布局和偏移，再用 Reduce、Scan、Softmax 和归一化引入跨元素依赖和数值稳定性。Reduce 比较树形归约、展开和 Grid-Stride 等策略，CUB 文章往下追到线程、Warp、Block 与设备级分发。Scan 区分并行步数与总工作量，Softmax 的在线更新为分块 Attention 提供直觉。GEMM 和卷积把这些技巧放进分块、复用、双缓冲和 implicit GEMM。

进阶篇把同一个 TileLang GEMM 和 PyTorch 放在一起测。作者先核对边界形状和数值，再从 Nsight Systems 的 CPU/GPU 时间线定位，随后看 Nsight Compute 的线程、共享内存和执行指标。增加流水级数能隐藏部分数据搬运时间，也会消耗共享内存。实际扫参里，最后一个更深的流水配置比最佳配置慢。跟练时应记录设备、形状、精度和计时范围，区分纯 GPU 耗时和外层调用耗时。 [手撕算子导读](https://dlog.com.cn/learn/operators/) · [TileLang GEMM 性能分析](https://dlog.com.cn/posts/advanced-kernels/gemm/01-nsight-systems/)

### 推理框架从最小系统走向并发

| dzyy-vLLM 阶段 | 公开文档能学到的内容 |
| --- | --- |
| V0 最小生成 | 顺着 Qwen3 组件、权重加载、Sampler 与 Engine，追踪一次分词、前向、采样、输出和终止。 |
| V1 KV cache | 预先构建物理页池，每个序列维护页表。理解位置如何映射到页，以及分配器何时登记、扩容和释放。课程目录另列了前缀复用。 |
| V2 连续批处理 | 按 token 步更新请求，完成者及时退出。长 Prefill 分成小块，与 Decode 交错并受 token 预算约束，收益重点看延迟分位数。 |
| V3 单卡优化 | 变长 Attention 与分页 KV 接口、算子融合、重叠 CPU 调度和 GPU 执行。异步提前提交后，EOS 的输出截断与 KV 页回收要等在途访问完成。 |
| V4 单机多卡 | 从公开的硬件互联篇入手，比较 NVLink、PCIe、NUMA 和异构卡。目录另列多卡执行与权重分片。 |
| V5 MoE 与专家并行 | 从稀疏路由理解总参数、每 token 激活参数和负载均衡；专家并行的完整实现另见课程目录的范围说明。 |

V3 的公开案例体现了性能与正确性之间的具体依赖。Attention 将变长序列按 token 打包，Decode 可直接从分页 KV 读历史数据。融合把残差加法与 RMSNorm 等操作合并，减少中间张量和内核启动。ZOS 利用 GPU 端的采样结果和 CPU 提前准备的位置、页表等元数据；当批次或行序变化、KV 页不够时，需要先处理在途结果。相关性能数据来自文中指定模型和批量条件。 [推理项目目录](https://dlog.com.cn/posts/inference/catalog/) · [异步调度实现](https://dlog.com.cn/posts/inference/v3/zos/) · [本仓库 Nano-vLLM 导读](infratech-summary.md)

### 分布式训练从账本走向基准

训练系列的四篇公开文章分别落在预算、数据并行、流水线调度和实测。预算用稳定短跑的吞吐估算完成时间，再按卡数和费用换算 GPU-hours。数据并行篇追踪梯度桶、反向通信重叠、ZeRO 和 FSDP 的参数生命周期。流水线篇比较 GPipe 的填充排空、1F1B 的交错，以及 Zero Bubble 如何安排可延后的权重梯度计算。

四卡报告用同一台 4×H100 PCIe 和固定负载比较 Qwen3 0.6B、1.7B、约 7B。作者的配置里 PP 在三个规模下吞吐最高，TP 的峰值显存最低。约 7B 时 DP 栏采用 FSDP2，CP 栏采用 CP×TP，且部分运行开了重算、改变了优化器状态精度。这个例子说明，结论需要随实际策略、互联、激活和模型规模一起读。 [训练预算](https://dlog.com.cn/posts/training/budget/overview/) · [四卡性能对比](https://dlog.com.cn/posts/training/performance/four-gpu/)

## 可和本仓库实验配合的三组练习

| 方向 | 最小实践 | 记录和验收 |
| --- | --- | --- |
| 单卡算子 | 对同一组矩阵实现 PyTorch 基线和一个 CUDA 或 Triton 算子。先查非整除形状，再改分块或向量化。 | 记录误差与容差、shape、dtype、预热和重复次数。用 GPU 计时与 profiler 解释至少一次变化。 |
| 推理服务 | 先沿 Nano-vLLM 跟踪页表，再用固定的短输入和长输入混合流量观察连续批处理和 Chunked Prefill。 | 同时报 TTFT、TPOT、端到端吞吐和峰值显存。更换配置时保留同一输入输出长度分布、并发与硬件。 |
| 多卡训练 | 先验证单卡，再用 DDP 运行相同目标负载。有条件时加一个分片或流水线版本。 | 固定模型、每步 token 数和精度，记录步时、集群吞吐、最大进程显存和通信。若运行策略因显存变化，单列出来。 |

[仓库学习路线](roadmap.md) · [实践实验](labs.md) · [资料索引](resources.md) · [dlog 逐篇阅读索引](dlog-reading-index.md)
