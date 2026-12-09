# M6 INT8 Linear 双架构验收

## 实现范围

末端 Linear 使用对称 INT8 权重逐输出通道量化。每行激活按运行时最大绝对值计算 scale，zero-point 为 0，四舍五入后限制到对称整数范围。点积使用有符号整数乘法和 INT32 累加，再用两个 scale 反量化到 FP32 并加 bias。默认走 FP32，可用 `EDGEINFER_LINEAR_KERNEL=int8` 开启分派，或用 `int8_scalar` 选择整数标量实现。无相应指令集时走整数标量，遇到非有限数据或不支持的累加深度时保留 FP32 路径。权重变更重新构建量化缓存。权重比例因子取自权重本身，激活比例因子在每个输入上动态计算，因此有标签的验证集只用于评估。 [Linear 源码](../source/layer/details/linear.cpp) · [整数点积](../source/utils/math/int8_linear.cpp) · [实现提交 `0e46b89`](../docs/CONTRIBUTIONS.md)

实测源码为 `abd6926`。初次回归发现 Linear 自动分配输出时的维度顺序与调用契约不一致，修正后两台原生机器均为 385/385。回归覆盖有符号点积、向量尾部、逐通道 scale、全零与非有限输入、bias 和权重缓存刷新。整图日志显示 x86 执行 AVX2，ARM64 执行 DOTPROD。 [x86 原始记录](runs/m6-x86/) · [ARM64 原始记录](runs/m6-arm64/)

## 算子耗时与权重负载

Linear 输入 512，输出 1,000，带 bias。每个配置重复 5 次，报告 Google Benchmark 实际时间的中位数。计时含逐行激活量化与反量化，权重在计时前准备。FP32 参考使用框架既有 Linear。

| 主机 | 行数 | FP32（µs） | INT8 标量（µs） | INT8 SIMD（µs） |
|---|---:|---:|---:|---:|
| AMD EPYC 9754 | 1 | 30.788 | 41.014 | 26.095 AVX2 |
| AMD EPYC 9754 | 8 | 305.035 | 338.726 | 202.529 AVX2 |
| 阿里云 ARM64 ECS | 1 | 58.635 | 23.328 | 20.296 DOTPROD |
| 阿里云 ARM64 ECS | 8 | 296.588 | 186.618 | 162.730 DOTPROD |

权重负载从 2,048,000 B 降为 516,000 B，减少 74.80%。后者含 512,000 个 INT8 权重和 1,000 个 FP32 scale。为了保留回退，运行时仍持有 FP32 权重，因此上述百分比仅描述量化权重副本。 [x86 微基准](runs/m6-x86/linear-bench.json) · [ARM64 微基准](runs/m6-arm64/linear-bench.json)

## 有标签验证

使用官方 Imagenette 160px 验证集，每个类别取按文件名排序的前五张，共 50 张。两端按相同预处理、文件哈希及 ImageNet 类别索引运行。回归权重把 50 张都预测成 494，两个分类精度均为 0/50，该权重的结果只用于回归。另用上游演示权重补测，二进制 SHA-256 为 `afdadeb462520c59e56ecab8a569366838b4eeec9b513d61bb2329912c3b37be`。两端结果如下。 [Imagenette](https://github.com/fastai/imagenette) · [样本清单](runs/m6-arm64/validation.csv) · [本地复测样本包](runs/fixed-inputs/imagenette-val-50.tar.gz)

| 指标 | FP32 | INT8 Linear |
|---|---:|---:|
| Top-1 | 33/50 | 34/50 |
| Top-5 | 45/50 | 45/50 |
| 两种模式 Top-1 预测相同 | 49/50 | 49/50 |

两端样本平均绝对 logit 差均约 0.02561，最大约 0.18408。对每张图计算 `Σ|INT8 − FP32| / Σ|FP32|` 后取均值，结果约为 1.302%。一个样本的差异不足以推断总体精度改善。该实验只替换末端 Linear，卷积仍为 FP32。 [x86 逐样本结果](runs/m6-x86/accuracy-demo.json) · [ARM64 逐样本结果](runs/m6-arm64/accuracy-demo.json)

## ResNet18 整图成本

两端固定一个 CPU 核，打包 BLAS，固定回归权重与 PPM，5 次预热后各采 35 次，交错执行三轮。表中 P50 汇总 105 个样本，RSS 取三轮进程峰值的中位数。

| 主机 | FP32 P50（ms） | INT8 P50（ms） | FP32 / INT8 RSS（KiB） |
|---|---:|---:|---:|
| x86-64 | 141.616 | 147.839 | 404,944 / 405,520 |
| ARM64 | 132.790 | 132.595 | 399,464 / 399,988 |

单层收益在模型级没有形成可复核的提升。两端固定图像 Top-1 均为 494，切换 INT8 后 1,000 个 logit 的最大绝对差约 0.02220。固定输入分类结果与有标签模型精度采用各自独立的权重与口径。 [固定样本与原始日志](runs/) · [复现脚本](../benchmarks/run_int8_linear.sh)
