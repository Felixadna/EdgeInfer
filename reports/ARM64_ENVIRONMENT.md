# ARM64 原生验收环境

环境采样日期为 2026 年 12 月 9 日。实验在阿里云上海 `ecs.c8y.xlarge` 上运行，规格为倚天 ARM、4 vCPU、8 GiB、40 GiB ESSD。主机配置来自控制台，以下 Linux 结果来自实例内实测。

| 项目 | 实测 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS，Linux 5.15.0-204-generic，`uname -m` 返回 `aarch64` |
| CPU | 4 个可用逻辑 CPU，亲和性 0–3，单 NUMA 节点，每核 1 线程。CPU 信息显示 ARM implementer `0x41`、part `0xd49`，频率信息为 3 GHz |
| 缓存 | 每核 L1d 64 KiB、L1i 64 KiB、L2 1 MiB，共享 L3 64 MiB。缓存行 64 字节 |
| 资源 | Linux 可见内存 7.2 GiB，无 Swap。依赖安装前系统盘可用 35 GiB。页大小 4096 字节 |
| 限制 | 打开文件数 65,535，线程栈 8 MiB。采样时虚拟内存与数据段为 unlimited |
| 编译与脚本 | GCC/G++ 11.4.0、CMake 3.22.1、Git 2.34.1、Python 3.10.12，Clang 未安装 |
| 构建依赖 | OpenBLAS 0.3.20、Armadillo 10.8.2、GTest 1.11.0、Google Benchmark 1.6.1、glog 0.5.0、OpenCV 4.5.4。OpenMP 与 GCC `libgomp1` 链接 |
| Profiling | `perf_event_paranoid=4`。当前 root 会话实测 `perf stat` 可采集 task-clock 和 cycles |

Linux CPU flags 提供 `asimd`、`asimddp` 和 `i8mm`。辅助向量读取结果为 `AT_HWCAP=805306367` 和 `AT_HWCAP2=193535`。给指令探针输入 3 时，二进制实际执行 `SDOT` 和 `SMMLA` 分别得到 −24 和 −48，反汇编保留了对应指令。FP32 NEON 则通过单独的 GEMM 原生验证执行。

模型子模块检出 `1e2dafaba60d183d4a5c946a40e3d4570cf01a21`。ResNet18 Batch 1 参数、权重、完整输出参考 CSV、Batch 8 参数和权重以及固定 PPM 的 SHA-256 与已保存的 x86 基准一致。模型仓库为固定提交的浅检出，主仓库保留完整历史。

[CPU 和资源原始记录](runs/arm64-native-1/environment-before.txt) · [编译器、依赖和 perf 命令输出](runs/arm64-native-1/toolchain.txt) · [指令执行](runs/arm64-native-1/isa-execution.txt) · [反汇编](runs/arm64-native-1/isa-disassembly.txt) · [模型及输入哈希](runs/arm64-native-1/model-input.sha256)
