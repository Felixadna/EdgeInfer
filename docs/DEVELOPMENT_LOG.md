# EdgeInfer 开发日志

## 2026-12-09

- 在阿里云 AArch64 上构建 Release 和 Debug。原始上游的 x86 专用头文件阻止 ARM 编译，最小移植版的 374 项测试全部通过。
- 完成实际 NEON、SDOT、SMMLA 执行及 ARM64 ResNet18 测量。两项长累加卷积触发旧门限，NEON 分段求和后 Release 与 Debug 各通过 380 项。x86 AVX2 和通用回退也按同样思路处理长点积。
- ARM 同机 BLAS Forward P50 为 134.610 ms，复用 legacy 为 259.009 ms。调试器从模型卷积命中 NEON 的 FMA 源码。 [ARM64 实测](../reports/M4_ARM64_MODEL_BENCHMARK.md)
- 完成单消费者 Conv2d–ReLU 改写。两端的两种 FP32 卷积配置各通过 382 项。ResNet18 减少 9 次 Layer 调用和 3,211,264 B 输出预留空间。 [M5 实测](../reports/M5_GRAPH_OPTIMIZATION.md)

## 2026-12-08

- 从公开 KuiperInfer 完整克隆，设置 `upstream`。检出固定 model_zoo 子模块，核对模型文件和 SHA-256。
- 阅读 Tensor、Runtime、PNNX、Layer、Profiler、Conv2d、Linear、构建和测试。做了三份真实 PNNX 参数文件的静态拓扑复算，选定内存规划和 CPU Kernel 作为候选。
- 新增基线运行脚本、批量 1 图像探针及采集脚本单元测试。上游编译从固定对象复制到每次实验的独立目录。
- 在 Windows 核验可用工具、仓库指针和已有模型文件。通过 SSH 核验租用的 x86-64 Linux 实例，并通过 Git 对象同步固定源代码。安装 Ubuntu 构建依赖，构建上游 Release 和独立 C++ 探针。
- 在同一实例验证 95 个 Tensor 用例和 5 个基线工具单测，采集三轮单卷积冒烟数据，校验并带回环境证据和原始日志。 [实测记录](../reports/M0_X86_BASELINE.md)
- 明确每次 Forward 的采样边界，编写独立的节点和算子类型统计脚本。Windows 上的报告工具测试和基线脚本测试合计 7/7 通过。 [进度](../CHANGELOG.md) · [采样设计](DESIGN_DECISIONS.md)
- 完整模型包通过 SHA-256、Git 对象和子模块提交检查。正式 M0 构建与 374 个 C++ 用例通过，采集三轮 ResNet18 Batch 1 的两种计时范围、上游单卷积和 Batch 8 的微基准，以及进程峰值 RSS。 [实测记录](../reports/M0_X86_BASELINE.md)
- M1 增加独立的 `ForwardWithProfile()`，记录节点、算子类型、Shape 和整数纳秒时间，输出 JSON Lines 及汇总表。通过 375 个 C++ 用例和 7 个 Python 用例，完成上游、关闭和开启采样的同机对照。 [Profiler 实测](../reports/M1_RUNTIME_PROFILE.md)
- M2 按原始模型节点身份绑定输出，根据实际执行顺序计算缓冲区最后使用点。双分支图正确返回两路结果。独立与复用模式通过全量回归和五轮对照，ResNet18 在两种输入下的完整输出一致。 [存储规划实测](../reports/M2_OUTPUT_STORAGE.md)
- M3 对照朴素、连续访问、分块、AVX2/FMA 和 OpenBLAS 的同形状 GEMM。在实际 Conv2d 中加入组内权重矩阵和可选后端，修复分组 1×1 的输入偏移。根据峰值 RSS 去除重复权重缓存，重新验证全量测试和三轮推理。 [卷积实测](../reports/M3_CONVOLUTION_KERNELS.md)
- M4 在 AArch64 交叉编译产物中验证 NEON 和 FP32 尾部。在关闭本机构建指令的 x86-64 路径复现并修复标量 Softmax 归一化和激活数值问题，重新通过 380 项回归。原生 ARM64 验收待设备。 [兼容性记录](../reports/M4_ARM64_COMPATIBILITY.md)


## M6 和 M7 工程验收（2026-12-09）

- 加入 INT8 Linear 的逐通道权重打包、动态激活量化及 AVX2、DOTPROD、标量路径。修复输出自动分配的特征与列顺序，两端各通过 385 项。
- 固定回归权重出现预测坍缩，保留原始回归并补测上游演示权重。两端使用相同 50 张带标签图，FP32 与 INT8 的 Top-1 预测一致 49 张，Top-5 正确数均为 45 张。
- 从独立 Release 源码快照比较累计优化路径，验证 C++ 共享库安装及调用。工程审计为上游 PNNX 参数的标量成员加上默认初始化。 [M6 量化](../reports/M6_INT8_QUANTIZATION.md) · [M7 性能](../reports/FINAL_BENCHMARK.md) · [M7 回归](../reports/FINAL_TEST_REPORT.md)
- 用对象生命周期修复测试夹具泄漏。ARM64 单独定位到 OpenMP 退出时的资源分配，在测试入口启用经 CMake 探测的清理函数。最终两端开启泄漏检测的 ASan 与 UBSan 各通过 385 项。 [诊断与最终证据](../reports/FINAL_TEST_REPORT.md)
