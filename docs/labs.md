# AI Infra 实践实验

实验目标是建立可复现的性能和故障排查习惯。每次实验都应保存环境版本、配置、命令、原始指标和结论。

## Lab 01：单卡基线与 GPU Profiling

**目标**

建立 CPU、GPU 和数据传输的基线，学会用 profiler 找到瓶颈。

**任务**

1. 实现向量加法、矩阵乘法或小模型推理。
2. 分别测量 CPU 时间、GPU kernel 时间、Host-to-Device 和 Device-to-Host 时间。
3. 使用 PyTorch Profiler 或 Nsight Systems 记录时间线。
4. 修改 batch size、数据类型和同步位置，解释性能变化。

**交付物**

- reports/lab-01-baseline.md
- 环境版本和完整运行命令
- 至少一张 profiler 截图或导出的时间线
- 一张包含吞吐、延迟、显存和传输时间的表格

## Lab 02：DDP、FSDP 与扩展效率

**目标**

理解复制式数据并行和分片式数据并行的内存、通信与吞吐权衡。

**任务**

1. 使用 torchrun 在单机多 GPU 上运行 DDP。
2. 记录 1、2、4 张 GPU 的吞吐和扩展效率。
3. 使用 FSDP2 改写训练脚本。
4. 模拟进程退出或节点中断，验证检查点恢复。

**交付物**

- 训练脚本和配置
- DDP 与 FSDP2 对比报告
- 显存峰值、通信时间、step time 和样本吞吐
- 失败恢复记录

## Lab 03：Kubernetes GPU 调度

**目标**

理解 GPU Device Plugin、Pod 资源请求、节点选择和队列准入。

**任务**

1. 在本地或云上创建一个可用 GPU 节点。
2. 部署 GPU Device Plugin，并运行请求 nvidia.com/gpu 的 Job。
3. 添加节点标签、亲和性和资源限制。
4. 选做：部署 Kueue，创建 LocalQueue 和 ClusterQueue，观察排队、准入和抢占。

**交付物**

- Kubernetes manifests
- kubectl describe 和事件记录
- 队列配置与资源配额
- 从 Job 提交到 GPU 执行的状态图

## Lab 04：vLLM 推理服务与指标

**目标**

建立可测量的 LLM 服务，并理解 batching、KV Cache 和延迟分位数。

**任务**

1. 启动一个小型模型的 vLLM 服务。
2. 用固定输入长度和并发度做基线压测。
3. 改变并发、最大 batch、上下文长度和 GPU 数量。
4. 采集请求数、等待请求、KV Cache、TTFT、TPOT 和端到端延迟。

**交付物**

- 启动配置和版本
- 压测脚本
- P50、P95、P99 延迟和 token 吞吐
- 显存与 KV Cache 使用率图表
- 一份性能瓶颈判断和下一步验证计划

## Lab 05：可观测性与故障演练

**目标**

把日志、指标和 trace 关联到一次请求或一次训练作业。

**任务**

1. 为服务或作业接入 OpenTelemetry。
2. 将 traces、metrics 和 logs 导出到本地后端。
3. 注入超时、请求积压、GPU OOM 或节点不可用故障。
4. 根据 dashboard、trace 和结构化日志完成定位与复盘。

**交付物**

- Collector 配置
- dashboard 或查询截图
- 故障时间线
- 根因、影响、修复和预防措施

## Capstone：小型 AI Infra 平台

选择一个训练或推理场景，组合以下能力：

- 容器化运行环境
- GPU 资源请求和调度
- 可恢复的训练或可扩展的推理服务
- 指标、日志和 trace
- 版本、配置和工件记录
- 基本的安全、配额和成本估算

最终提交一份架构说明、运行手册、性能报告和故障复盘。验收重点是系统是否可复现、可观测、可恢复，以及关键取舍是否由数据支持。
