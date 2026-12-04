# AI Infra 资料索引

资料按学习阶段整理。优先使用官方文档，项目版本变化时以项目当前文档为准。访问日期：2026-12-03。

## GPU、CUDA 与通信

想按顺序入门 GPU 算子，可先看 [CUDA 专项路线](cuda-learning-path.md)中的前置资料、官方样例和每周验收。

| 主题 | 资料 | 用途 |
| --- | --- | --- |
| CUDA 编程模型 | [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) | GPU 执行模型、内存、kernel 和高级特性 |
| NCCL | [NVIDIA NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/) | 多 GPU 集合通信、拓扑和故障处理 |
| CUDA 基础课程 | [CUDA Training and Tutorials](https://developer.nvidia.com/cuda-education-training) | 按课程和示例入门 CUDA |
| GPU 容器 | [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/) | 在容器中使用 NVIDIA GPU |
| GPU 性能 | [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) | 系统级时间线和跨 CPU/GPU 分析 |

## PyTorch 与分布式训练

| 主题 | 资料 | 用途 |
| --- | --- | --- |
| DDP | [Distributed Data Parallel Tutorial Series](https://docs.pytorch.org/tutorials/beginner/ddp_series_intro) | 从单机多卡到多机训练 |
| FSDP2 | [torch.distributed.fsdp.fully_shard](https://docs.pytorch.org/docs/main/distributed/fsdp.fully_shard.html) | 参数、梯度和优化器状态分片 |
| FSDP 概念 | [FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP1_tutorial.html) | 理解分片、通信和显存权衡 |
| PyTorch Distributed | [Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html) | 进程组、启动方式和分布式 API |
| Profiler | [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | 训练和推理的算子与时间分析 |

## Kubernetes、调度与训练平台

| 主题 | 资料 | 用途 |
| --- | --- | --- |
| GPU 调度 | [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) | Device Plugin、GPU 资源请求和节点调度 |
| Device Plugin | [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) | 理解硬件资源如何暴露给 Pod |
| 调度器 | [Kubernetes Scheduler](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/) | 过滤、打分和绑定 |
| 工作负载准入 | [Kueue Concepts](https://kueue.sigs.k8s.io/docs/concepts/) | 队列、配额、准入、公平共享和抢占 |
| Slurm GPU | [Slurm GRES](https://slurm.schedmd.com/gres.html) | HPC 集群中的 GPU 资源调度 |
| Ray 集群 | [Ray Cluster Launcher](https://docs.ray.io/en/latest/cluster/vms/references/ray-cluster-cli.html) | 启动、配置和回收分布式集群 |
| GKE AI/ML | [AI/ML orchestration on GKE](https://docs.cloud.google.com/kubernetes-engine/docs/integrations/ai-infra) | 云上 GPU、TPU 和训练推理编排 |

## 推理与服务

| 主题 | 资料 | 用途 |
| --- | --- | --- |
| vLLM 服务 | [Distributed Inference and Serving](https://docs.vllm.ai/en/v0.6.5/serving/distributed_serving.html) | 单机多 GPU 和多节点推理 |
| vLLM 指标 | [Production Metrics](https://docs.vllm.ai/en/stable/serving/metrics.html) | 请求、缓存、token 和延迟指标 |
| NVIDIA Triton | [Triton Inference Server](https://github.com/triton-inference-server/server) | 多框架模型服务、动态批处理和指标 |
| NVIDIA Dynamo | [Dynamo](https://github.com/ai-dynamo/dynamo) | 面向大模型推理的分布式服务组件 |
| TensorRT | [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/) | 推理图优化和 GPU 加速 |

### 推理框架延伸阅读

- [InfraTech 仓库导读](infratech-summary.md)：概览推理、训练与性能优化资料，并关联 Nano-vLLM 入门文章和配套 Notebook。

## 可观测性、可靠性与安全

| 主题 | 资料 | 用途 |
| --- | --- | --- |
| OpenTelemetry | [What is OpenTelemetry?](https://opentelemetry.io/docs/what-is-opentelemetry/) | 统一生成、采集和导出 telemetry |
| 信号模型 | [OpenTelemetry Signals](https://opentelemetry.io/docs/concepts/signals/) | Traces、Metrics、Logs 和 Baggage |
| Collector | [Collector Configuration](https://opentelemetry.io/docs/collector/configuration/) | 组织 receiver、processor、exporter 和 pipeline |
| vLLM 追踪 | [Distributed Tracing](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/distributed-tracing.html) | 在 Kubernetes 中关联推理日志、指标和 trace |
| Prometheus | [Prometheus Documentation](https://prometheus.io/docs/introduction/overview/) | 指标采集、查询和告警基础 |
| Kubernetes 安全 | [Kubernetes Security](https://kubernetes.io/docs/concepts/security/) | 身份、授权、Pod 安全和网络边界 |

## 学习路线与读书笔记

- [AI Infra 系统详解](ai-infra-systems-notes.md) 以实际数据流、显存账本、请求调度和性能基准串联三套资料。
- [AI Infra 学习路线与 dlog 阅读笔记](ai-infra-blog-notes.md) 梳理前置知识、算子、分布式训练与推理部署，并附练习验收方法。
- [dlog 公开文章逐篇阅读索引](dlog-reading-index.md) 按专题整理 46 篇公开文章的原文链接和阅读要点。
- [AIInfraGuide 逐章笔记](ai-infra-guide-chapter-notes.md) 按 107 个站内页面整理完整正文与导读，附每页源文件。
- [篇内参考论文与配套源码](ai-infra-linked-sources.md) 补充原始论文、官方资料与 dlog 源码走读。

## 阅读方法

1. 先读概念页，建立组件边界和数据流。
2. 再读 quickstart，把最小系统跑起来。
3. 最后读 API、性能、故障和安全章节。
4. 每篇资料都记录一个可以验证的假设和一个实验指标。
5. 对版本敏感的命令记录版本号，不把旧版参数当作长期接口。

## 资料筛选标准

- 是否由项目维护者或官方组织发布。
- 是否说明版本、前置条件和限制。
- 是否包含可运行示例或可检查的指标。
- 是否能帮助理解系统行为，而不是只展示安装步骤。
- 是否能与仓库中的实验互相验证。
