# gitinfratest

AI Infra 学习路线、资料索引与实践实验仓库。

> **AI 生成说明**：本仓库的学习路线、资料索引和实验说明等原创内容均由 AI 生成，用于学习与实验。引用的外部资料以原始来源为准。

这个仓库面向希望从软件工程、机器学习或云原生基础进入 AI Infrastructure 的学习者。内容围绕 GPU、分布式训练、数据与存储、集群调度、模型服务、可观测性和成本治理组织，优先链接官方文档与可复现实验。

## 使用说明

1. 按目标挑起点。第一次接触 AI Infra 就从[学习路线](docs/roadmap.md)开始；想学推理，先看 [InfraTech 导读](docs/infratech-summary.md)；想写 CUDA 算子，先做 [CUDA 专项路线](docs/cuda-learning-path.md)的前置自测；想做分布式训练，从 [Lab 02](docs/labs.md) 开始。
2. 从[资料索引](docs/resources.md)选择一篇对应的文章或练习，读完记录一个想验证的问题。
3. 做一个最小实验，记录设备、版本、命令、基线和结果，再按[每周计划](docs/weekly-plan.md)继续。

可以直接在 GitHub 阅读。[详细使用说明](docs/getting-started.md)包括本地克隆方法、不同硬件条件下的起步路径，以及一条只需 Python 的 KV cache 估算示例。

## 学习入口

- [CUDA 专项路线](docs/cuda-learning-path.md)：前置知识清单、CPU 入门练习、首个 CUDA kernel 和八周算子训练。

- [AI Infra 系统详解](docs/ai-infra-systems-notes.md)：串起模型、算子、分布式训练、推理与强化学习，附显存和延迟算例。
- [学习路线](docs/roadmap.md)：按阶段组织知识、产出物和验收标准。
- [资料索引](docs/resources.md)：官方文档、项目主页和进阶阅读。
- [实践实验](docs/labs.md)：从单卡基线到多租户 GPU 集群的练习。
- [12 周计划](docs/weekly-plan.md)：适合按周推进的学习节奏。
- [术语表](docs/glossary.md)：常见 AI Infra 概念和缩写。

## 推荐顺序

1. 先完成 Linux、Python、Git、网络和容器基础。
2. 用 CUDA 和 PyTorch 建立单卡与多卡性能直觉。
3. 学习 NCCL、DDP、FSDP 和检查点，理解训练扩展的瓶颈。
4. 进入 Kubernetes GPU 调度、Kueue 或 Slurm 等资源管理。
5. 使用 vLLM 或 Triton 搭建服务，补齐批处理、缓存和延迟指标。
6. 最后把可观测性、可靠性、安全和成本控制加入端到端项目。

## 仓库约定

- 文档优先引用官方资料，并记录适用范围和验证日期。
- 实验应记录硬件、软件版本、配置、命令和指标。
- 不提交模型权重、凭据、数据集副本或包含敏感信息的日志。
- 变更流程见 CONTRIBUTING.md。

## 许可说明

仓库包含学习笔记、链接、实验说明和学习示例。引用的外部项目和文档遵循各自许可证。
