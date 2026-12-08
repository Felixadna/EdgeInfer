# M0 x86-64 实测记录

## 环境和版本

- 设备为 AutoDL CPU 实例，Ubuntu 22.04.4 LTS，AMD EPYC 9754，容器配额为 32 个逻辑 CPU 和 60 GiB。支持 AVX2 和 FMA，数据盘为 50 GiB XFS。
- KuiperInfer 固定为 `64e9561b505431ce0720c800296e2c60e15bebae`。编译使用 GCC 11.4.0、CMake 3.22.1、Release 和上游 `-march=native` 选项。动态库链接 OpenBLAS、OpenMP、Armadillo 和 glog。
- 公开模型固定为 model_zoo 的 `1e2dafaba60d183d4a5c946a40e3d4570cf01a21`。

## 正式基线

正式运行通过全部 374 个 C++ 用例。包校验、固定模型哈希、构建日志、ResNet18 的 CSV 数值用例和测量样本已归档。ResNet18 Batch 1 使用固定 `224×224` RGB 渐变图和 FP32 权重，OpenMP 与 BLAS 均设为单线程。每个计时范围跑三轮，每轮预热 10 次、采集 100 次。三轮的 top-1 类别索引均为 494。

| 计时范围 | 轮次 | 均值 ms | P50 ms | P95 ms | P99 ms | 峰值进程 RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 1 | 167.38 | 166.63 | 176.24 | 179.14 | 418036 |
| Forward | 2 | 170.11 | 168.76 | 182.45 | 191.83 | 418360 |
| Forward | 3 | 168.84 | 167.96 | 181.79 | 185.53 | 418080 |
| 图像端到端 | 1 | 170.84 | 169.51 | 180.68 | 194.93 | 418172 |
| 图像端到端 | 2 | 176.23 | 174.49 | 186.84 | 188.40 | 418316 |
| 图像端到端 | 3 | 172.12 | 170.49 | 184.96 | 189.88 | 417916 |

上游 Google Benchmark 的三轮中位数为 149.46 ms（单卷积）和 1395.24 ms（ResNet18 Batch 8，一次处理 8 张）。基准库、图像探针和上游数值回归各自记录。RSS 采自整个进程。 [正式基线原始数据](runs/m0-x86-run1/)

## 独立冒烟检查

独立检查先验证了 95 个上游 Tensor 用例、38 个 Runtime／表达式／解析器用例，以及分组卷积和 MobileNet 的 3 个数值用例。五个基线工具单测也已通过。

单卷积 `BM_Convolution/64/32/160/160/3/3` 在 OpenMP 和 BLAS 单线程条件下运行三轮，Google Benchmark 每轮执行 5 次。三轮时间为 146.44、150.34、138.16 ms，均值 144.98 ms，中位数 146.44 ms，样本标准差 6.22 ms。该结果为单卷积微基准，ResNet18 Forward 和图像端到端延迟另行采集。

[构建日志、Tensor 单测与原始 Benchmark JSON](runs/m0-x86-smoke/)

## 额外的分支图正确性检查

同一个 `1×1×4×4` 输入并行送入步长 2 的 MaxPool 和 ReLU，预期分别产生 `1×1×2×2` 和 `1×1×4×4` 两路输出。固定版本在 `activation.cpp:86` 因 ReLU 的输入和输出 Shape 不一致终止，退出码 134。`ReverseTopoSort()` 对 Runtime 节点重新排序后，`InitOperatorOutput()` 仍按位置关联原 PNNX 节点和 Runtime 节点，位置相同已不足以确定绑定关系。这个样例用于验证后续的按 operand 身份绑定和输出存储规划，独立于上游 374 个 GoogleTest 用例。

[复现输入、驱动和原始日志](runs/m0-x86-smoke/shape-order-repro/)
