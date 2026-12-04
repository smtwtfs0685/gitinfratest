# gitinfratest 使用说明

在 GitHub 打开 README 就能开始。先挑一个与你当前目标最相关的方向，读对应资料，再做一个有明确验收指标的小实验。想按周推进，可以直接采用 [12 周计划](weekly-plan.md)。

## 按目标选择入口

| 我想学什么 | 先看哪里 | 第一份产出 |
| --- | --- | --- |
| 对 AI Infra 还没形成整体认识 | [学习路线](roadmap.md) 的阶段 0–1，再读 [博客笔记](ai-infra-blog-notes.md) 和 [术语表](glossary.md) | 一张从输入到 GPU 的数据流图，注明哪一步在 CPU、哪一步在 GPU。 |
| 想学大模型推理 | [InfraTech 导读](infratech-summary.md) → [配套链接读书笔记](infratech-linked-reading.md) → [实践实验](labs.md) 的 Lab 04 | 一份 KV cache 估算或一次固定负载的推理基线，能解释 TTFT 与 TPOT。 |
| 想学 CUDA 算子开发和性能优化 | [CUDA 专项路线](cuda-learning-path.md) → CPU 前置练习 → NVIDIA 向量加法 → [Lab 01](labs.md) | CPU 布局程序，再做带边界测试的 CUDA 向量加法与一张单卡正确性、性能对照表。 |
| 想学分布式训练 | [AIInfraGuide 逐章笔记](ai-infra-guide-chapter-notes.md)的训练部分 → [Lab 02](labs.md) | 同一模型在不同卡数下的步时和显存记录。 |
| 想做部署、调度和运维 | [学习路线](roadmap.md) 的集群和模型服务阶段 → [实践实验](labs.md) 的 Lab 03、04 或 05 | 一份 GPU Job、服务配置或故障时间线，并附日志或指标。 |

[资料索引](resources.md) 适合按主题查官方文档。想追文章里的公式、代码和原始论文，可以打开 [论文与源码笔记](ai-infra-linked-sources.md) 或 [dlog 逐篇索引](dlog-reading-index.md)。

[系统详解](ai-infra-systems-notes.md) 适合跟着从模型的数据流读到算子、调度和分布式训练，并用算例验证显存和传输成本。

## 在本地使用

只阅读时可以直接用 GitHub。需要离线查阅或保存学习记录时，用已安装的 Git 克隆仓库，再用编辑器打开 README。

```text
git clone https://github.com/smtwtfs0685/gitinfratest.git
cd gitinfratest
```

仓库主要提供 Markdown 学习资料与实验任务。执行实验时，按相关官方项目或 Notebook 配置其依赖、模型和硬件。只有 CPU 时可以做显存计算、画调度流程和阅读小型实现；有单卡再做算子计时或服务基线；有多卡再比较并行与通信。

## 第一次动手：估算 KV cache

有 Python 3 就能运行。这个例子假设单个序列有 4096 个 token，模型有 32 层、8 个 KV 头，头维度 128，KV 元素占 2 字节。K 与 V 各存一份。

```text
python -c "layers, kv_heads, head_dim, bytes_per_value, tokens = 32, 8, 128, 2, 4096; n = 2 * layers * kv_heads * head_dim * bytes_per_value * tokens; print(f'{n / 1024**2:.0f} MiB')"
```

运行结果是 `512 MiB`。把最后一个数改成 `8192` 后，结果应为 `1024 MiB`。Windows 上若 Python 已安装但使用的是 Python Launcher，可以将 `python` 换成 `py`。这个估算只针对所列假设下的逻辑 KV 数据。真实服务还要考虑模型权重、分页余量、并发、工作区和并行布局。继续读 [Nano-vLLM 的仓库导读](infratech-summary.md)，再用 [Lab 04](labs.md) 测量服务指标。

## 如何记录和验收

1. 写下一个能验证的问题，例如增加上下文长度后，单条请求的逻辑 KV 容量怎样变化。
2. 固定模型、版本、设备和输入，保存基线及运行命令。
3. 每次改变一个变量，记录预期与实测。单卡实验可记录误差、耗时或显存，多卡实验记录步时、吞吐和通信，服务实验记录 TTFT、TPOT、吞吐和延迟分位数。
4. 把配置、输出、结论及其适用范围写入自己的报告。完成一个实验并能解释结果后，再选下一项。

[返回仓库首页](../README.md) · [学习路线](roadmap.md) · [实践实验](labs.md)
