# 12 周 AI Infra 学习计划

每周建议安排 4 到 8 小时。每周都要保留一个可运行产出和一页复盘。

| 周次 | 主题 | 产出 |
| --- | --- | --- |
| 1 | Linux、Git、Python、容器 | 开发容器和机器诊断清单 |
| 2 | 网络、HTTP、RPC、存储基础 | 请求链路图和存储选型笔记 |
| 3 | CUDA 执行模型和显存 | 向量加法与矩阵乘法基线 |
| 4 | Profiling 和性能分析 | profiler 时间线与优化假设 |
| 5 | PyTorch DDP 和 torchrun | 单机多 GPU 吞吐报告 |
| 6 | NCCL、通信和 FSDP2 | DDP/FSDP2 显存与通信对比 |
| 7 | 检查点、数据管线和容错 | 可恢复训练实验 |
| 8 | Kubernetes、Device Plugin、GPU 调度 | GPU Job manifest |
| 9 | Kueue 或 Slurm | 队列、配额和公平性实验 |
| 10 | vLLM、Triton、batching、KV Cache | 推理服务与压测报告 |
| 11 | OpenTelemetry、Prometheus、SLO | dashboard、trace 和告警 |
| 12 | Capstone | 架构说明、运行手册和复盘 |

## 每周复盘模板

- 本周要解释的系统现象：
- 使用的版本、硬件和配置：
- 运行命令：
- 观察到的指标：
- 最可能的瓶颈：
- 失败过的方案：
- 下一周要验证的假设：
