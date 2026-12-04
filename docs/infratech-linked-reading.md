# InfraTech 篇内链接读书笔记

本页补充 [InfraTech 导读](infratech-summary.md)。从 [原仓库 README](https://github.com/CalvinXKY/InfraTech#readme) 去重后得到 83 条明确指向知乎文章或回答的链接，取得 56 篇正文并整理逐篇要点，另外 27 篇遇到站点验证，仅保留入口。GitHub 侧取得并核对了 23 份子目录 README 和 26 个完整 Notebook，另一个 PyTorch 计算图 Notebook 只核对了文件开头与对应原文。未执行 Notebook 或复现实验。资料核对于 2026-12-04。

## 按目标怎么用

- **先懂调度**　依次看 Nano-vLLM、手写调度器和 vLLM V1 KV cache。记下一个请求从入队、分配块、前向到 EOS 回收的状态变化。
- **先懂显存**　对照 vLLM 显存管理、SGLang RadixAttention、MLA 和线性注意力缓存，再用对应 Notebook 核对张量形状。区别需要常驻的模型权重与随请求长度和状态增长的 KV。
- **先懂性能**　从 Profiling 阅读引导起步，再比较 Chunked Prefill/Flash Decoding、Ulysses、PD 传输、Swap 与弹性切换。一次性能对照只改变一个变量。
- **先懂强化学习基础设施**　先看 Megatron⇄SGLang 调度、vime 结构与共卡权重同步，再追 R3 约束与状态切换。分开记录推理显存释放、权重同步、缓存重建和对齐验证。

## 已读的知乎原文

### 模型结构与数学基础

| 原文 | 读到的要点 |
| --- | --- |
| [超细图解MLA计算流&吸收矩阵对比分析](https://zhuanlan.zhihu.com/p/1948769945132470860) | 沿 Q、KV、O 三条通路比较 MHA 形态与吸收矩阵后的 MQA 形态，用缓存容量、投影计算和运行阶段解释取舍。 |
| [彻底搞懂RoPE计算原理：从1D到3D](https://zhuanlan.zhihu.com/p/2023493768003724514) | 从二维旋转与点积推导相对位置，再把角度分配到不同维度和图像、视频维度，配合 Notebook 看 Q/K 的实际排列。 |
| [入门基础：分布式训练/推理基础：集合通信原理与实践](https://zhuanlan.zhihu.com/p/2006011081177457311) | 对 Gather、AllGather、Reduce、AllReduce、Scatter、ReduceScatter 和 All-to-All 分别画每个 rank 的输入输出，注意沿哪一维拼接。 |
| [入门知识：从LoRA到Multi-LoRA：原理&代码实践](https://zhuanlan.zhihu.com/p/1984729458444363168) | 由低秩分解进入权重增量训练，再追多 adapter 共用基座时的批内调度与计算排布。 |
| [不用PyTorch从零实现MLP训练全流程](https://zhuanlan.zhihu.com/p/1988895482320266895) | 手写支持自动求导的 Tensor 和基本层，再在两组二维数据上训练 MLP，最后看决策边界。 |
| [PyTorch结构可视化：交互式DeepSeekV3计算图](https://zhuanlan.zhihu.com/p/1977414887736112704) | 用交互计算图从模型层级追到 DeepSeekV3 子模块和张量流，配套文章给出打开方式与操作。 |
| [PyTorch中基于CUDA IPC的进程间Tensor共享简介](https://zhuanlan.zhihu.com/p/2019510762004050171) | 区分 CUDA IPC 句柄与实际数据，比较同卡跨进程引用、跨卡读取和 PyTorch 显式或隐式共享。 |
| [关键特性FlashMLA：深度解析FlashMLA，一文读懂大模型加速新利器](https://zhuanlan.zhihu.com/p/27976368445) | 沿公式、分块、Warp Group、双缓冲和分页 KV 地址管理看 FlashMLA 的执行数据流。 |
| [推理框架适配Kimi/QwenNext线性注意力:方案&公式&代码](https://zhuanlan.zhihu.com/p/1971883340031328850) | 区分全注意力 KV 页与线性注意力递推状态，再看混合层缓存分组与算式改造。 |

### 推理概念、并行与引擎

| 原文 | 读到的要点 |
| --- | --- |
| [入门知识：大模型推理并行策略(DP/TP/PP/SP/EP)原理简介](https://zhuanlan.zhihu.com/p/2003423046342554380) | 从 DP 的请求副本、TP 的线性层拆分、PP 的层段、SP 的序列和 EP 的专家分派建立初步对照，练习可检查各 rank 形状。 |
| [入门知识：LLM推理采样(Sampling)常见知识概览](https://zhuanlan.zhihu.com/p/1981752176578667658) | 比较温度、Top-K、Top-P、Min-P、惩罚与贪心。采样算子的执行顺序会改变筛选后分布，应固定随机种子做对照。 |
| [入门知识：Speculative Decoding投机推理的原理与常见方案](https://zhuanlan.zhihu.com/p/1978037808544370747) | 区分独立小模型、辅助头和 N-gram 等数据匹配候选，并把命中率、验证、缓存与输出 token 一起评估。 |
| [快速理解并行投机解码(DFlash/DSpark)](https://zhuanlan.zhihu.com/p/2069029506447417522) | 先核对 DFlash 的并行候选和 DSpark 在其上的额外结构，再比较作者给出的 vLLM 实测设置；Notebook 同时有数值案例。 |
| [入门知识：推理的非确定性运算](https://zhuanlan.zhihu.com/p/1997403964413608619) | 区分从采样引入的随机性与浮点规约顺序造成的不确定性，再读两套框架的控制选项适用的版本。 |
| [入门知识：大模型推理量化(Quantization)基础速览](https://zhuanlan.zhihu.com/p/2005335401469083798) | 先分清存储位宽和计算位宽，再检查量化误差、Scale、输入输出精度与内核支持的耦合。 |
| [推理框架极简入门：用Nano-vLLM搭建知识体系](https://zhuanlan.zhihu.com/p/2008285806222132143) | 用同一请求串通分词、逻辑块到物理槽位映射、Scheduler、Model Runner、采样与回收。 |
| [vLLM(二)：vLLM Scheduler逻辑难啃？先手搓一个基础调度器](https://zhuanlan.zhihu.com/p/1988193790129902960) | 作者用模拟模型和队列可视化展示调度、新请求进入、已完成退出及批次选择，便于先验证状态机。 |
| [SGLang(二)：手撕SGLang KV Cache核心逻辑：快速理解RadixAttention](https://zhuanlan.zhihu.com/p/1994495318197305400) | 从物理显存槽和碎片入手，自建 Radix Tree，跟踪查找、插入、节点分裂、引用与淘汰。 |
| [vLLM为什么没在prefill阶段支持cuda graph？](https://www.zhihu.com/question/7987565201/answer/2012589977544991690) | 按 Prefill 可变形状与图捕获的限制理解作者所述版本，区分图覆盖范围、padding 与编译成本。 |
| [入门知识：大模型推理核心概念与术语总结](https://zhuanlan.zhihu.com/p/1983137653336585901) | 从特性、性能指标、引擎和依赖建立术语表，随后能把 TTFT、TPOT 和吞吐对应到引擎环节。 |
| [入门知识：LLM推理并行优化的必备知识](https://zhuanlan.zhihu.com/p/1937449564509545940) | 先推导矩阵行和列切分的输出关系，再把拼接或归约放到线性层、注意力层及层间。 |
| [Nano-vLLM架构介绍](https://zhuanlan.zhihu.com/p/2010638958783131701) | 从 Engine、Scheduler、Model Runner 看 Nano-vLLM 模块边界，适合作为详细源码笔记的前置。 |
| [vLLM(一)：vLLM框架快速入门引导](https://zhuanlan.zhihu.com/p/1984742841528902530) | 从服务框架的需求往下追 Engine Core、Scheduler、KV Manager、Model Runner 和 Attention。 |
| [SGLang(一)：看不懂SGLang?先试试miniSGLang！](https://zhuanlan.zhihu.com/p/1986026310913528033) | 对照 miniSGLang 的顶层对象、调度引擎、前向计算与代码目录，之后再看 Radix 缓存专题。 |
| [vLLM(八)：vLLM DP特性与演进方案分析](https://zhuanlan.zhihu.com/p/1909265969823580330) | 沿 Engine Core、数据并行 busy loop 和 wave 看进程如何协调，然后比较多 API Server 与 Ray 方案。 |
| [vLLM(九)：LLM推理数据并行负载均衡(DPLB)浅析](https://zhuanlan.zhihu.com/p/1927317160889386326) | 分别以请求数和资源压力做路由，解释为什么同样数量的长短请求可造成不均衡。 |

### 缓存、调度与性能

| 原文 | 读到的要点 |
| --- | --- |
| [入门知识：ChunkedPrefill&FlashDecoding原理详解](https://zhuanlan.zhihu.com/p/1988996116017086993) | 把 Prefill 拆成片段以控制每轮工作量，再看 Decode 如何分割历史 KV，并用块级最大值、指数和或 log-sum-exp 合并。 |
| [vLLM(七)：vLLM的prefix cache为何零开销](https://zhuanlan.zhihu.com/p/1896927732027335111) | 文章的零开销指作者所述版本在零命中时接近关闭缓存的性能。阅读双向空闲队列、块池、哈希索引和引用计数，避免把结论推广到所有负载。 |
| [3.0x提升:推理Ulysses并行优化与DeepSeekV3/V3.2实践](https://zhuanlan.zhihu.com/p/1995776941110878482) | 通过 All-to-All 在序列与头维间重排 attention 数据。DeepSeekV3 与 V3.2 的计算组成不同，原文分别说明应用位置和收益条件。 |
| [KV cache用池化的数据会比重算更快吗？](https://www.zhihu.com/question/1954115162412942829/answer/1964780161137381481) | 把已缓存 KV 的传输量与计算 Prefill 的时间建模比较。结论要带上序列长度、缓存形态、网络及调度开销。 |
| [LinearAttention在KV cache的存储上有多大优势？](https://www.zhihu.com/question/1974064489159730057/answer/1974067690864928547) | 比较递推固定状态与全注意力按 token 增长的缓存，再考虑混合模型、多前缀复用和离散快照保存粒度。 |
| [SGLang(三)：Profiling数据采集与分析入门](https://zhuanlan.zhihu.com/p/2004605638760763526) | 从服务和客户端采集 trace，分别对齐 Python 调用、GPU kernel、时间线和多卡结果。 |
| [vLLM(三)：vLLM显存管理详解](https://zhuanlan.zhihu.com/p/1916529253169734444) | 按模型权重、运行时与 KV cache 解释 GPU 用量，结合 snapshot 区分显存分配与实际占用。 |
| [vLLM(四)：核心模块：vLLM V1 KV cache 管理机制剖析](https://zhuanlan.zhihu.com/p/1954128446398633139) | 用 Scheduler 串起 KV Manager 的逻辑页与 Model Runner 的物理缓存。按 Pool、Table、Layer、Block、Slot 追实际读写位置。 |
| [vLLM(五)：vLLM V1 Scheduler的调度逻辑&优先级分析](https://zhuanlan.zhihu.com/p/1900957007575511876) | 文章以 vLLM 0.8.4 的 V1 调度为具体快照，区分 waiting、running、抢占、跳过和恢复，再讨论优先级设计。 |
| [vLLM(六)：vLLM框架V1演进分析](https://zhuanlan.zhihu.com/p/1894423873145004335) | 从 V0 的架构瓶颈追到 V1 的 Engine、统一调度和缓存管理变化，版本细节应结合历史分支理解。 |
| [PD分离（一）：vLLM PD分离方案浅析](https://zhuanlan.zhihu.com/p/1889243870430201414) | 把 Prefill/Decode 设计问题放在一起，对比 Connector、Dynamo、Mooncake 与 SGLang 的技术路径。 |
| [PD分离（二）：vLLM PD分离KV cache传递机制详解与演进分析](https://zhuanlan.zhihu.com/p/1906741007606878764) | 从 V0 与 V1 的连接器辨清控制面和数据面，核对 P/D 并行度、布局、传输方向及链路竞争。 |
| [AF分离：Attention与FFN分离(AFD)方案解析](https://zhuanlan.zhihu.com/p/1952393747112367273) | 根据 Attention 与 FFN 的算力和通信画像比较拆分方案，关注跨阶段激活交换和拓扑。 |
| [关键特性EPLB：MoE并行负载均衡，EPLB的深度解析与可视化](https://zhuanlan.zhihu.com/p/29963005584) | 对比全局重排和冗余专家，检查 EPLB 怎样在均衡与数据搬运或冗余占用之间取舍。 |
| [如何评价NVIDIA发布的大模型推理PD分离架构Dynamo？](https://www.zhihu.com/question/15465759171/answer/129570965681) | 从路由、资源调度、KV 传输和可扩展部署理解 Dynamo 的设计动机与文章当时的范围。 |
| [推理性能优化：GPU/NPU Profiling阅读引导](https://zhuanlan.zhihu.com/p/1981436859470074335) | 通过 GPU 与 NPU 的 profiler 时间线找算子间隙、计算与通信冲突，再定位值得放大的局部。 |
| [推理性能优化：分布式推理优化思路](https://zhuanlan.zhihu.com/p/1937556222371946860) | 按 MoE 的 Attention 和 FFN 分开做账，比较通信调度、序列拆分、输出投影和专家并行。 |
| [1.5x提升:PD分离KV cache传输的实践经验](https://zhuanlan.zhihu.com/p/1946608360259577576) | 以 TransferEngine 和 Connector 看部署中的 MLA、GQA 异构布局传递。文中收益须连同网络与模型环境阅读。 |
| [1.3x提升:LLM推理优化:MLA算力均衡实践](https://zhuanlan.zhihu.com/p/1950677392017330369) | 作者处理长短请求在不同 DP 域上的 Prefill 算力倾斜，通过跨 DP 混合序列并行与输出投影调整验证收益。 |
| [1.3x提升:vLLM推理的Swap特性实践](https://zhuanlan.zhihu.com/p/1999536171961828862) | 比较缓存换出、换入和重算，关键变量含介质、传输路径、并发及显存压力。作者性能数字属于案例。 |
| [PD分离+弹性伸缩/角色切换的实践笔记](https://zhuanlan.zhihu.com/p/2026227681419600454) | 从 Prefill 与 Decode 各自的负载波动理解扩缩容与角色切换，额外观察 KV 迁移与服务状态。 |

### PyTorch、LoRA 和训练推理协作

| 原文 | 读到的要点 |
| --- | --- |
| [降低RL训推共卡开销：SGLang/vLLM的无缝切换实现与分析](https://zhuanlan.zhihu.com/p/2002748926185469778) | 用休眠释放部分推理资源、用热更新恢复权重，分析维持虚拟地址与复用 CUDA Graph 的条件。 |
| [RL训推调度与切换（Megatron⇄SGLang）机制解析](https://zhuanlan.zhihu.com/p/2028552054742763264) | 以 Ray placement group、推理睡眠和显存回收串起 Megatron 与 SGLang 的交替运行。 |
| [vime：融合slime与vLLM的RL框架](https://zhuanlan.zhihu.com/p/2047767807237141302) | 沿 slime 与 vLLM 的职责拆分看训练和 rollout 接口，并将对齐、设备适配、跨节点 PD 压测分开阅读。 |
| [vime×Ascend：共卡模式适配与实践](https://zhuanlan.zhihu.com/p/2050254430709272722) | 从两套 sleep/wake、内存回收、权重传输等路径定位 昇腾共卡适配问题。 |
| [MoE-RL训推一致性：R3原理与性能验证](https://zhuanlan.zhihu.com/p/2052417693177864733) | MoE 路由变化会放大训练与 rollout 的概率差。R3 在 rollout 记录路由，训练时回放并比较对齐与性能。 |
| [vime+MemAgent：记忆智能体的RL后训练](https://zhuanlan.zhihu.com/p/2052871664728380768) | 用多轮样本更新固定大小记忆，检查记忆保存位置、训练轨迹如何展开，以及与原生长上下文的比较条件。 |
| [教你训一个会调用工具的Agent：RL τ-bench](https://zhuanlan.zhihu.com/p/2053877694224392348) | 沿 τ-bench 环境、Agent 多轮工具调用、数据轨迹和 vime 插件入口理解后训练的系统组成。 |
| [Slime适配vLLM后端的实践笔记](https://zhuanlan.zhihu.com/p/2033132330064285846) | 将训练侧和 rollout 后端拆开读，观察 RolloutManager 与 Engine 的适配，以及 Megatron/FSDP 的验证范围。 |
| [RL共卡权重同步：vLLM与训练框架之间的IPC实践](https://zhuanlan.zhihu.com/p/2044116178860298908) | 训练侧分批将参数元数据和 IPC 句柄交给推理侧。多卡场景还需检查 GPU UUID、训练分片到 HF 名称的映射以及同步完成边界。 |

## GitHub 配套材料

### 分词、块管理、调度与前缀复用

先用一个序列记下位置和缓存块。再用多请求看等待队列与运行队列，最后比较块哈希与 RadixTree 复用粒度。

[nano_vllm.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/nano_vllm.ipynb) · [vllm_basic_scheduler.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/vllm_basic_scheduler.ipynb) · [sglang_radix_attention.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/sglang_radix_attention.ipynb) · [attention_mla_flops_with_prefix_cache.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/attention_mla_flops_with_prefix_cache.ipynb)

### 长请求、缓存预算与内核

分离调度分块与内核分块，核对在线合并和状态存储，再比较传输、分配与计算三个成本项。

[chunked_prefill_and_flash_decoding.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/chunked_prefill_and_flash_decoding.ipynb) · [kv_cache_transfer_vs_recomputation.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/kv_cache_transfer_vs_recomputation.ipynb) · [linear_attention_kv_cache_size.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/linear_attention_kv_cache_size.ipynb) · [cuda_graph.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/cuda_graph.ipynb) · [MLA_diff_mode_mfu_calculation.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/deepseek_v3/MLA_diff_mode_mfu_calculation.ipynb)

### 采样、投机与量化

从可手算的概率分布和量化误差起步，记录 top-k/top-p 顺序以及投机接受率。环境示例和模型下载按源文件要求另行配置。

[LLM_sampling.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/LLM_sampling.ipynb) · [speculative_decoding.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/speculative_decoding.ipynb) · [dflash_dspark_principle.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/dflash_dspark_principle.ipynb) · [quantization.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/quantization.ipynb)

### 并行、通信与诊断

对每个 rank 核对张量形状，然后从 trace 和 snapshot 判断等待与显存来源。ZMQ 可用来理解框架组件的消息模式。

[parallel_strategies.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/parallel_strategies.ipynb) · [ulysses_mha_demo.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/ulysses_mha_demo.ipynb) · [collective_operations.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/deeplearning_framework/collective_operations.ipynb) · [sglang_profiling_from_scratch.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/sglang_profiling_from_scratch.ipynb) · [vllm_mem_snapshot.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/vllm_mem_snapshot.ipynb) · [zmq_practice.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/zmq_practice.ipynb)

### 模型、训练与训推协作

先从 MLP 训练和 LoRA 理解参数变化，再看 RoPE、视觉数据融合与模型结构。共卡场景重点检查显存、同步和训练/推理执行顺序。

[mini_dl_framework.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/deeplearning_framework/mini_dl_framework.ipynb) · [LoRA_to_Multi_LoRA.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/multi_lora/LoRA_to_Multi_LoRA.ipynb) · [rope_principle.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/models/modules/rope_principle.ipynb) · [vision_text_merge_demo.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/models/kimi_k_2_5/vision_text_merge_demo.ipynb) · [torch_process_share_tensor.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/deeplearning_framework/torch_process_share_tensor.ipynb) · [switch_role_update_weights.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/llm_infer/switch_role_update_weights.ipynb) · [training_infer_colocate.ipynb](https://github.com/CalvinXKY/InfraTech/blob/main/rl/training_infer_colocate.ipynb)

另可结合 [交互计算图说明](https://github.com/CalvinXKY/InfraTech/tree/main/pytorch_vista)、[模型目录](https://github.com/CalvinXKY/InfraTech/tree/main/models)、[3D 模型架构工具](https://github.com/CalvinXKY/InfraTech/tree/main/models/3d_model_arch_tool) 和 [RL 练习目录](https://github.com/CalvinXKY/InfraTech/tree/main/rl)。模型卡用于确认 DeepSeek、Kimi、GLM、Qwen 等采用的模块，把模型结构、并行策略和缓存账本连接起来。IPC 示例的单卡、多卡、训练端权重格式与框架版本依各目录说明核对。

## 未取得正文的 27 条链接

这些链接返回了知乎验证页。本节根据 README 保留文章入口，可先用已公开的配套 Notebook 或模型卡学习相关主题。

- [Slime非共卡下的权重同步优化：P2P分片](https://zhuanlan.zhihu.com/p/2055241439756525802)
- [图解Infra视角下的强化学习性能问题(浅析)](https://zhuanlan.zhihu.com/p/1986888818738086656)
- [入门知识：如何快速理解PyTorch自动梯度（Autograd）的原理？](https://www.zhihu.com/question/1981438452038922346/answer/1988169697171100179)
- [PyTorch显存管理介绍与源码解析（一）](https://zhuanlan.zhihu.com/p/680769942)
- [PyTorch显存管理介绍与源码解析（二）](https://zhuanlan.zhihu.com/p/681651660)
- [PyTorch显存管理介绍与源码解析（三）](https://zhuanlan.zhihu.com/p/692614846)
- [PyTorch分布式训练基础--DDP使用](https://zhuanlan.zhihu.com/p/358974461)
- [Context Parallelism的原理与代码浅析](https://zhuanlan.zhihu.com/p/698447429)
- [FP8计算在模型训练中的应用](https://zhuanlan.zhihu.com/p/26825649731)
- [DeepSeekV4中RoPE设计解析](https://zhuanlan.zhihu.com/p/2029134107490132079)
- [超细图解DSA计算流&性能对比与优化分析](https://zhuanlan.zhihu.com/p/1963371483985319543)
- [用注意力知识分析DSA(DeepSeek Sparse Attention)的设计逻辑](https://zhuanlan.zhihu.com/p/1962162900111172920)
- [线性注意力(LinearAttention)的原理与细节(AlphaDeltaGate)解析](https://zhuanlan.zhihu.com/p/1969419528065773811)
- [Qwen3 VL多模态解析](https://zhuanlan.zhihu.com/p/2023058271653602626)
- [VLM视觉-语言融合流程解析（Kimi K2.5/VL）](https://zhuanlan.zhihu.com/p/2018404307385500510)
- [DeepSeek V4 哪些亮点值得关注？](https://www.zhihu.com/question/2030963929510310856/answer/2031734018199270833)
- [入门基础：手写最基础的训练过程](https://zhuanlan.zhihu.com/p/687327516)
- [入门基础：梯度近似运算与雅可比(Jacobian)矩阵](https://zhuanlan.zhihu.com/p/687815257)
- [入门基础：Transformer基础模型代码实现--极简版(One-Page)](https://zhuanlan.zhihu.com/p/691126108)
- [Query和Key在注意力机制中长得几乎一模一样，为什么还要分开?](https://www.zhihu.com/question/1934742507746464833/answer/1961698275406096016)
- [为什么transformer的FFN需要先升维再降维？](https://www.zhihu.com/question/665731716/answer/1965427268001183164)
- [为什么线性注意力中K头数小于V头数？](https://www.zhihu.com/question/1978396956591141184/answer/1978404558473549228)
- [AI模型优化的必修课：参数搜索/自动调优](https://zhuanlan.zhihu.com/p/1991878121566279093)
- [LLM大模型显存计算公式与优化](https://zhuanlan.zhihu.com/p/687226668)
- [LLM预训练模型MFU计算器](https://zhuanlan.zhihu.com/p/20401860293)
- [DeepSeekV3 MFU计算工具与算式](https://zhuanlan.zhihu.com/p/26107304514)
- [PyTorch显存可视化与Snapshot数据分析](https://zhuanlan.zhihu.com/p/677203832)

[返回 InfraTech 导读](infratech-summary.md) · [仓库使用说明](getting-started.md)
