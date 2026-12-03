# AI Infra 术语表

| 术语 | 含义 |
| --- | --- |
| AI Infra | 支撑数据处理、训练、推理、调度、监控和治理的软硬件系统。 |
| Accelerator | GPU、TPU 或其他用于加速张量和并行计算的处理器。 |
| CUDA | NVIDIA 的 GPU 编程平台和运行时生态。 |
| Kernel | 在 GPU 上执行的一段并行计算程序。 |
| Stream | CUDA 中用于组织异步操作和依赖关系的执行序列。 |
| NCCL | 面向多 GPU 集合通信的 NVIDIA 库。 |
| DDP | DistributedDataParallel，每个进程持有一份模型副本并同步梯度。 |
| FSDP | Fully Sharded Data Parallel，将参数、梯度和优化器状态分片到多个 rank。 |
| AllReduce | 在所有 rank 上聚合数据并让每个 rank 获得聚合结果的集合通信。 |
| AllGather | 收集所有 rank 的数据并在每个 rank 上形成完整结果。 |
| ReduceScatter | 先规约，再把结果分片分发给各 rank。 |
| Checkpoint | 用于恢复训练或服务状态的模型、优化器和元数据快照。 |
| Device Plugin | Kubernetes 用于发现和暴露 GPU 等专用设备资源的插件机制。 |
| GRES | Slurm 的 Generic RESources，用于描述和调度 GPU 等资源。 |
| Kueue | Kubernetes 工作负载队列和配额管理系统。 |
| ClusterQueue | Kueue 中管理一组资源配额、借用和公平共享的集群级队列。 |
| LocalQueue | Kueue 中命名空间范围的工作负载入口。 |
| Prefill | LLM 推理中处理输入上下文并建立 KV Cache 的阶段。 |
| Decode | LLM 推理中逐 token 生成输出的阶段。 |
| KV Cache | 保存注意力键值状态、避免重复计算的推理缓存。 |
| Continuous Batching | 将不同到达时间的请求动态合并到迭代中的批处理方式。 |
| TTFT | Time To First Token，从请求到首个输出 token 的时间。 |
| TPOT | Time Per Output Token，生成阶段每个输出 token 的平均时间。 |
| SLI | Service Level Indicator，衡量服务行为的指标。 |
| SLO | Service Level Objective，对 SLI 设定的目标范围。 |
| Error Budget | 允许服务偏离 SLO 的预算，用于平衡可靠性和交付速度。 |
| OpenTelemetry | 生成、采集和导出 traces、metrics、logs 等 telemetry 的开源框架。 |
| Idempotency | 同一操作重复执行时仍能得到一致有效结果的性质。 |
| Backpressure | 下游处理不过来时限制上游继续产生工作的机制。 |
| Capacity Planning | 根据流量、资源、性能和可靠性目标估算容量的过程。 |
