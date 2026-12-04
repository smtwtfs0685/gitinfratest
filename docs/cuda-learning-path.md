# CUDA 学习路线：从前置知识到单卡算子优化

这条路线适合想做 **CUDA C++ 算子开发、GPU 性能分析和推理算子优化** 的学习者。先用一张 NVIDIA GPU 跑通正确性、计时和分析，再升级到模型算子。按每周 6–8 小时给出 8 周参考，已经会的基础可以用自测跳过。资料查阅日期：2026-12-04。

## 1. 写第一个 kernel 前要补什么

| 前置知识 | 学到什么程度 | 从哪里学，有什么可以动手 |
| --- | --- | --- |
| Linux 终端与 Git | 会在终端找文件、看报错、用 `PATH` 找编译器，以及克隆、切分支、用 `git diff` 看改动。远程 GPU 用到 SSH 时再补连接与文件传输。 | MIT Missing Semester 的 [Shell](https://missing.csail.mit.edu/2026/course-shell/) 和 [Git](https://missing.csail.mit.edu/2026/version-control/)，都有动手练习。 |
| C++ 基础与内存 | 会写循环和函数，会用 `const float*`、`float*`、`std::vector<float>` 与 `size_t`。能解释 `p[i]`、数组越界、`vector.data()` 的生命周期，以及元素数和字节数的区别。只有 Python 基础就优先补这里。 | [LearnCpp 指针](https://www.learncpp.com/cpp-tutorial/introduction-to-pointers/)、[指针算术与下标](https://www.learncpp.com/cpp-tutorial/pointer-arithmetic-and-subscripting/)有代码；[dlog C/C++ 回顾](https://dlog.com.cn/posts/cuda02/cpp%E5%9B%9E%E9%A1%BE/)是中文知识地图，按漏洞回查。 |
| 编译、链接和调试 | 能把 `.cpp` 编译为可执行程序；碰到 `undefined reference`，会先检查定义所在的文件或库是否参与链接；能打断点、看局部变量和调用栈。单文件先用编译器，多文件再用 CMake。 | [CMake 官方教程](https://cmake.org/cmake/help/latest/guide/tutorial/index.html) 第 1 步只做可执行文件与库链接；[MIT 调试与 Profiling](https://missing.csail.mit.edu/2026/debugging-profiling/)有调试练习。 |
| 线性代数、形状和内存布局 | 会算点积、转置以及 `(M×K) @ (K×N) → (M×N)`。会从 `(row, col)` 算内存偏移，区别连续、转置视图和行间有填充的输入。线代证明可以后补。 | [3Blue1Brown 矩阵乘法](https://www.3blue1brown.com/lessons/matrix-multiplication/)讲直觉；[NumPy strides](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html)有可运行例子，NumPy 这里以字节为单位。 |
| 浮点与正确性 | 知道换加法顺序可能改变尾数；能解释近零值需要绝对误差、大数还要看相对误差。先用小整数输入手算，再用固定随机种子和更高精度的 CPU 参考检查多项累加。 | NVIDIA [Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/) 第 2–3 章有重排、舍入与点积算例；第一次只读这两章的相关段落。 |
| CPU / GPU 分工与并行直觉 | 知道 CPU 发起工作、GPU 线程处理数据。向量加法各元素独立，求和则要合并部分结果。能画出 CPU 准备数据 → 传入 GPU → 执行 → 取回结果的路径即可。 | NVIDIA [Intro to CUDA C++](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)有 CUDA 示例；先看内存分配、复制、启动、结果检查。 |

**入门自测**：能从一个一维 `float` 缓冲区读到二维矩阵的指定元素，写出 CPU 向量加法并对照预期输出，再解释为什么 `n` 个 `float` 要分配 `n * sizeof(float)` 字节。达到这个程度就可以开始 CUDA；C++ 重度模板、操作系统完整课程、Transformer、NCCL、Docker 和 Kubernetes 都可以等具体项目需要时再学。

### 无 GPU 就能做的 C++ 练习

从仓库根目录运行下面的命令，需要支持 C++17 的编译器，无第三方依赖。Linux / WSL 用 `g++` 或 `clang++`，原生 Windows 如已配置 MinGW 也可用 `g++`；使用 MSVC 时在 Developer Command Prompt 用 `cl`。

```bash
c++ -std=c++17 -Wall -Wextra -pedantic docs/examples/cuda-prereq-layout.cpp -o cuda-prereq-layout
./cuda-prereq-layout
```

```powershell
g++ -std=c++17 -Wall -Wextra -pedantic docs/examples/cuda-prereq-layout.cpp -o cuda-prereq-layout.exe
.\cuda-prereq-layout.exe
```

```bat
cl /std:c++17 /EHsc /W4 docs\examples\cuda-prereq-layout.cpp /Fe:cuda-prereq-layout.exe
cuda-prereq-layout.exe
```

[练习源码](examples/cuda-prereq-layout.cpp)用一个 2×3 矩阵，每行在缓冲区里占 5 个 `float`。`(1,2)` 的元素偏移是 `1*5+2=7`，不能把逻辑列数 3 当作步长。程序检查偏移、转置结果和有效字节与缓冲区字节的区别，成功时打印 `layout check passed`。先手算再跑；把转置代码里的输入步长 `input_stride` 改为 `cols`，确认检查能抓住错误后恢复。再试 3×2 或输入输出都带填充。这个练习的元素步长与 NumPy 的字节步长通过 `sizeof(float)` 换算。

## 2. 配置环境并运行官方向量加法

- **Linux / 远程 Linux**：按 NVIDIA [Linux 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)确认系统和主机编译器受支持，再查 [CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/)与 [GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)。已有远程环境时，先核对现有版本。
- **Windows + WSL 2**：按 [Microsoft WSL 文档](https://learn.microsoft.com/en-us/windows/wsl/install)与 [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)确认硬件和工具支持。显卡驱动来自 Windows 主机，WSL 内选择仅安装 Toolkit 的方式，别在 WSL 内另装 Linux GPU 驱动。做 profiler 实验前查 WSL 的工具支持限制。
- **只有 CPU**：先做上面的 C++ 练习，再实现串行求和、矩阵乘法和稳定 Softmax。等可以使用受支持的 NVIDIA GPU，再做 kernel、Sanitizer 和计时；CPU 练习不能验证 GPU 同步、内存访问或性能。

```bash
nvidia-smi
nvcc --version
cmake --version
```

`nvidia-smi` 确认 GPU 与驱动是否可见；标题中的 CUDA 版本表示驱动支持情况。`nvcc --version` 才能确认当前命令行实际调用的是哪个 CUDA 编译器。PyTorch 能在 GPU 上运行也不等于终端里已有 `nvcc`。需要排查编译器时看 [NVCC 官方手册](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)。

用 NVIDIA 官方 [CUDA Samples 构建说明](https://github.com/NVIDIA/cuda-samples#building-a-single-sample)和 [vectorAdd 源码](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/0_Introduction/vectorAdd)。选择与你的 Toolkit 匹配的上游版本并记录 `git rev-parse HEAD`。下面以采用 `cpp/` 目录结构的版本、Linux 或 WSL 的单配置构建为例。将 `90` 换成自己 GPU 的计算能力编号，例如 `8.6` 写作 `86`。

```bash
git clone https://github.com/NVIDIA/cuda-samples.git
cd cuda-samples
# 需要与本机 Toolkit 匹配的版本时，先切到对应标签，再核对样例路径。
git rev-parse HEAD
cmake -S cpp/0_Introduction/vectorAdd -B build-vector-add -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build-vector-add
./build-vector-add/vectorAdd
```

检查输出是否报告 CPU 与 GPU 结果匹配（上游使用统一内存的版本会显示 `Unified Memory: CPU and GPU answers match`）。自己重写时改用显式复制，依次做：主机输入及 CPU 参考、设备缓冲区、H2D 复制、`kernel<<<grid, block>>>`、同步并检查错误、D2H 复制和结果比较。第一次可用 `cudaGetLastError()` 查启动错误，再用 `cudaDeviceSynchronize()` 检查执行阶段错误；其他 CUDA API 调用也检查返回值。先支持 `N=1、255、256、257、1025` 和固定 block 大小 256，特别解释尾部为什么要有 `i < n`。如果允许 `N=0`，主机端直接处理空输入，别启动零大小的 grid。

上面的样例源码若支持通过参数指定长度，可以直接练习边界检查：

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-vector-add/vectorAdd 257
```

自己的实现也要检查进程退出码和数值比较结果，上游示例的输出或返回码不一定按同一规则报告错误。

## 3. 八周路线与每周验收

| 周 | 读什么、写什么 | 做到这一步再往下 |
| --- | --- | --- |
| 1 · 前置基础 | 完成 CPU 布局练习；写 CPU 向量加、求和与朴素 GEMM；用一次断点或输出定位错用的步长。 | 能手算偏移，能解释数组的元素数和字节数，程序能独立编译。 |
| 2 · CUDA 启动与边界 | 学 Grid、Block、Thread、SM、Warp 和主机/设备内存；对照 [Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) 和 [dlog 线程映射](https://dlog.com.cn/posts/cuda04/cuda%E5%85%A8%E5%B1%80%E5%9D%90%E6%A0%87%E8%AE%A1%E7%AE%97/)重写向量加。 | 各边界长度对齐 CPU 结果，并用 Compute Sanitizer 的 `memcheck` 检查越界。 |
| 3 · 内存与时间 | 先做矩阵拷贝，再做朴素转置和共享内存分块转置。读 NVIDIA [矩阵转置案例](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)里的访问图和源码。 | 测 `31×33`、`1024×1024` 等形状，说明哪个版本是连续访问、哪个版本有共享内存 bank conflict。原文简化为正方形整 tile，自己补边界。 |
| 4 · Reduce | 写块内树形求和，再把每块结果用第二次 kernel 汇总；感兴趣再试 warp shuffle。对照 NVIDIA [reduction 样例](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/2_Concepts_and_Techniques/reduction)和 [dlog Reduce](https://dlog.com.cn/posts/cuda08/reduce01/)。 | 奇数长度、全零、正负混合通过。能解释 block 内同步的范围，以及为什么普通 kernel 的 `__syncthreads()` 不能等待其他 block。 |
| 5 · GEMM | 做线程负责一个输出的朴素实现，再做共享内存分块；读 [dlog GEMM](https://dlog.com.cn/posts/cuda14/matmul/)和 NVIDIA [cuBLAS](https://docs.nvidia.com/cuda/cublas/)。 | 比较 CPU 参考、朴素版、分块版和库基线。测一组非方阵及不整除 tile 的 M/N/K，记录布局、转置、输入和累加精度；别把行主序数组直接按列主序解释。 |
| 6 · Softmax 与归一化 | 写 `exp(x-max)/sum(exp(x-max))` 的稳定版本，先拆成可验证步骤，再写适合特定行宽的融合版本。比较 [Triton 作者维护的 Fused Softmax 示例](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)；有余力再做 RMSNorm。 | 大幅值有限输入仍有有效输出，各行概率和约为 1。覆盖行宽 `127/128/129` 并说明融合减少了哪些中间访存。 |
| 7 · 性能分析 | 选一个慢算子做完整分析。用 Nsight Systems 看主机、复制和 GPU 时间线，再用 Nsight Compute 看目标 kernel 的内存或计算指标。 | 提交一条可复现的假设链：现象 → 指标证据 → 一次变量改动 → 对照结果 → 适用范围。 |
| 8 · 小项目 | 在 GEMM、Reduce、Softmax 中选一项整理为作品；想接 PyTorch 时参照 [自定义 C++ / CUDA 算子教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。 | 有运行命令、正确性测试、性能表、环境记录和至少一个未改善的例子或已知限制。扩展到不同类型、步长或设备前先明确接口契约。 |

中文阅读入口：[AIInfraGuide 逐章笔记](ai-infra-guide-chapter-notes.md)的「AI Infra 前置基础」「CUDA 编程与算子优化」和 [dlog 逐篇索引](dlog-reading-index.md)的「CUDA 学习之路」。AIInfraGuide 前置部分先挑 C/C++、数学里的矩阵运算和 GPU 硬件概论，PyTorch、Transformer 与集合通信留到需要时回读。以上阅读顺序是面向单卡 CUDA 的取舍，实验按 [Lab 01](labs.md) 的报告方式记录。

## 4. 怎么测才知道自己进步了

1. **先保正确性**。设置 CPU 参考、固定种子和边界形状，按误差量级定 `atol/rtol`。公布容差、最大绝对误差及失败形状。用 [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) 的 `memcheck` 排查设备内存错误，共享内存访问有疑问用 `racecheck`，屏障或 warp 同步有疑问用 `synccheck`。工具结果与数值对照都要做。
2. **拆开时间**。kernel 耗时用同一 stream 上的 CUDA events 包住目标操作，等待结束 event 后读时间；用 CPU 时钟测端到端时，计时终点须包含所测 GPU 工作的完成，并写明是否含 H2D、D2H、分配。固定输入分布、形状、精度和版本，预热、重复测量、报告中位数和波动。参考 NVIDIA [异步执行](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)和 [Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)的 Timing 与 Bandwidth。
3. **用工具定位原因**。[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)回答整条流程时间花在哪；[Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)回答单个 kernel 的瓶颈可能是什么。用普通运行测耗时、用 profiler 收集证据；高 occupancy 不保证更快。
4. **每个优化保留基线**。拷贝/转置可报告有效带宽：理论读取字节数与写入字节数相加除以时间，并与 profiler 的实际传输量分开。GEMM 可报告 `2*M*N*K / 秒数` 的常用近似 FLOP/s，注明数据类型、精度模式和对照库。用 cuBLAS 对照时检查列主序约定，或用 cuBLASLt 明确指定布局，同时记录允许的数学模式。至少保留一个小输入和一个大输入，说明启动开销、带宽或计算瓶颈如何随规模变化。

一份可复现记录最少包含：GPU 型号、系统、驱动、Toolkit、编译命令、输入形状与布局、数据类型与累加精度、基线版本、计时范围、预热与重复次数、误差和耗时。跨实现比较性能时，核对硬件、精度、布局和计时范围是否一致。

## 5. 做完单卡再分方向

- **通用 CUDA 性能**：用 [NVIDIA CCCL / CUB](https://github.com/NVIDIA/cccl) 校准 Reduce 和 Scan，先会用库实现做对照，再读线程、Warp、Block、Device 的划分。GEMM 想继续优化再学 [CUTLASS](https://docs.nvidia.com/cutlass/latest/) 与 Tensor Core，先确定目标 GPU 和数据类型支持。
- **大模型推理算子**：先补 PyTorch 张量形状、步长、dtype、设备和 stream，再补 Transformer 的矩阵乘法、归一化、Softmax 与 Attention。能解释 `QKᵀ → Softmax → PV` 中哪些中间结果占内存后，再看 [FlashAttention 作者源码](https://github.com/Dao-AILab/flash-attention)。这个阶段可以用 Triton 对照，但保留一个你能单步解释的 CUDA C++ 实现。
- **CUDA 框架与多卡**：会写独立算子后再接 PyTorch，覆盖非连续输入策略、设备选择、当前 stream 与 dtype；有多卡任务时再学拓扑、Peer-to-Peer、NCCL 和通信重叠。PTX/SASS、CUDA Graph、架构专用指令放到 profiler 已暴露相应问题时学习。

[返回首页](../README.md) · [通用路线](roadmap.md) · [资料索引](resources.md) · [实践实验](labs.md)
