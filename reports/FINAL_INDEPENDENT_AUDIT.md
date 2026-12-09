# EdgeInfer 最终独立技术审计

审计基线 `954baca`，KuiperInfer 上游 `64e9561b505431ce0720c800296e2c60e15bebae`。证据来自 Git 历史与源码、原始实验文件、独立复算以及两台原生 Linux 主机的复测。另由同系列审阅者核查实验留痕，作为补充检查。以下结论按证据区分历史数据与版本复跑。

**结论为通过，可作为正式求职项目交付。** 两项影响正确性的图执行缺口已修复。两端最新 Release 的四种卷积设置各通过 387 项，C++ 安装后调用和启用泄漏检查的 ASan/UBSan 复测也都通过。范围为可信的静态视觉图和两台原生 Linux CPU 设备。

## 1. 影响交付的问题

| 严重度 | 证据 | 处理 |
|---|---|---|
| 高 · 多输入拓扑 | 旧 DFS 每次从新起点重新编号。双输入分支在 `sum` 汇合时，较晚遍历的分支生产者可能排在汇合节点之后。ARM64 用合法静态 FP32 图复现退出 134，报告 `end_time (5) < start_time (6)`。编号方式继承自上游，EdgeInfer 的存储规划暴露了错误顺序。 | `38b6c16` 改用全图共享编号，并验证每条边的顺序。新测试对独立和复用模式都检查顺序与结果。 [Runtime](../source/runtime/runtime_ir.cpp) · [旧日志](runs/independent-audit/arm64-before/prior-multi.log) |
| 高 · 重复操作数 | 同一生产者出现两次时，旧 `input_operands` 只收录第一个对象，有序参数列表记录了两个独立对象。第二个位置没有可用 Tensor。ARM64 用合法 `add(@0,@1)` 且两个位置引用同一 operand 复现退出 134。 | 同一个 operand 共用绑定，有序列表保留两个参数位置。新增测试检查正负值的逐值结果，并显式保障单生产者单输出契约。 [旧日志](runs/independent-audit/arm64-before/prior-repeated.log) · [新回归](../test/test_runtime/test_output_storage.cpp) |
| 中 · Linux 复现入口 | Windows 的 Git 导出给部分 shell 脚本写入 CRLF，ARM 上重放报 `pipefail` 选项无效。M5/M6 还可继承其他实验开关，M5 单项回归失败后原先会继续计时。历史 M5 两端四组记录实际均为退出 0，执行轨迹验证了不同配置。 | 固定 shell 脚本 LF，复现手册注明 Git 导出方式。M5/M6 固定受控模式，M5 回归失败返回非零。 [Git 属性](../.gitattributes) · [复现手册](../docs/REPRODUCTION_GUIDE.md) |
| 中 · 历史运行的提交归属 | M7 计时来自 `1314736`。初轮脚本在计时结束后因示例调用私有 Init 退出 1。之后的 `ac6f621` 包含两端新的全量 Release、安装及示例验证。历史最终 sanitizer 是另一组记录。 | 保留原文件。本次独立快照 `726bb26` 对应的证据同时记录源码、绑核、编译选项、哈希、动态链接及退出状态。 |

## 2. 18 项代码与证据审查

| 模块 | 代码事实与审查结论 |
|---|---|
| 1. RuntimeGraph 与拓扑 | PNNX、Layer 注册和 DFS 执行基础来自上游。EdgeInfer 修正输出 Shape 以及本次的多起点和重复绑定。执行仍为顺序调度。 [Runtime](../source/runtime/runtime_ir.cpp) |
| 2. 双分支 Shape | `PlanOperatorOutput` 按唯一的算子名找到 PNNX 节点，再取单个 output operand 的 Shape，修正了按重排前后数组位置绑定。两种 Shape 和返回顺序有回归。 [存储规划](../source/runtime/runtime_op.cpp) · [测试](../test/test_runtime/test_output_storage.cpp) |
| 3. 最后消费者 | 拓扑编号确定后计算 `end_time`，图输出延长至 Forward 末尾。复用仅允许 `last_use < start`，保护当前算子读取的输入。 [Runtime](../source/runtime/runtime_ir.cpp) |
| 4. 共享所有权 | 槽按完整 Shape 含 Batch 分组，多个 RuntimeOperand 引用拥有存储的 Tensor。图输出可在图销毁后存活，下次 Forward 可能覆盖共享值。Expression 等 Layer 可替换输出指针，实际分配由 Layer 决定。 [计划](../source/runtime/runtime_op.cpp) · [Expression](../source/layer/details/expression.cpp) |
| 5. 49→17 | 按 PNNX Shape、实际执行顺序及消费者区间复算，与各轮统计一致。49 个规划输出仍在，规划存储槽从 49 到 17。 |
| 6. 52.38% | 预留字节从 22,988,704 到 10,946,464，按原值计算比例。属于 Build 规划容量，峰值逻辑活跃输出为 6,422,528 B。 |
| 7. 约 2.9% RSS | 历史 M7 独立/复用的进程峰值 RSS 三轮中位数为 x86 418,184/406,196 KiB、ARM 412,220/400,332 KiB，分别下降约 2.87% 和 2.88%。 [x86 原样本](runs/m7-x86/) · [ARM 原样本](runs/m7-arm64/) |
| 8. Conv2d 权重缓存 | `InitIm2ColWeight` 根据选择只生成逐通道或组内打包布局中的一种，基础 FP32 权重仍保留。 [卷积](../source/layer/details/convolution.cpp) · [缓存复测](M3_CONVOLUTION_KERNELS.md) |
| 9. 打包 BLAS | `ConvIm2Col → ComputePackedOutput`，组内一次 Armadillo GEMM，再加 bias。legacy 同样可调用 BLAS，变化是卷积权重打包和调用粒度。 |
| 10. 实际后端 | 两端原生 ELF、CPU 能力、动态依赖和四种选项回归匹配。x86 FP32 AVX2/FMA 和 ARM NEON 的启用以源码分派与对应硬件证据为准，跨架构不可用时走分块。INT8 的两端实跑日志有 `avx2` 与 `dotprod`。XML 反映配置回归，不能单独作为指令证明。 [源码](../source/utils/math/gemm.cpp) · [跨架构](FINAL_ARCHITECTURE_VALIDATION.md) |
| 11. NEON | AArch64 四 lane FP32 FMA、分段累加与尾部处理，接入真实卷积可选路径。代表 GEMM 上 NEON 15.377 ms，OpenBLAS 5.747 ms。整图加速的主因是打包 BLAS。 [实机正确性与调用链](M4_NEON_CORRECTNESS.md) · [微基准](M4_NEON_BENCHMARK.md) |
| 12. Conv2d–ReLU | 检查静态、同 Shape、FP32、唯一消费者及无额外参数属性。保留 ReLU 输出 operand，卷积输出上原位执行同一个激活函数。重建依赖与内存计划，实际 trace 49→40；继续启用融合时槽位为 16。 [图规则](../source/runtime/graph_optimization.cpp) · [用例](../test/test_runtime/test_graph_optimization.cpp) |
| 13. INT8 Linear | 有符号点积与 INT32 累加，权重逐列、激活动态逐行量化，两种 scale 反量化再加 bias。AVX2 先扩宽再乘加，ARM 用 SDOT。I8MM 只在独立探针。可选低精度范围为 Linear，其余模型走 FP32。 [INT8 Kernel](../source/utils/math/int8_linear.cpp) · [Linear](../source/layer/details/linear.cpp) |
| 14. PNNX 参数 | 早期 UBSan 定位到 `Parameter` 移动时的未初始化 bool。补 `b/i/f` 默认值并保留既有字段布局。 [源码](../include/runtime/pnnx/ir.h) · [初始原始日志](runs/m7-x86/sanitizer/asan-ubsan.log) |
| 15. OpenMP 清理 | 测试入口用 CMake 探测到的 `omp_pause_resource_all` 在结束后释放资源，解决可独立重现的 ARM libgomp 退出残留。生产路径未增加该行为。 [CMake](../test/CMakeLists.txt) · [测试入口](../test/test_main.cpp) |
| 16. 三类动态检查 | 历史双机 XML、唯一用例 ID 和日志相符。新一轮使用独立源码、Debug、通用 ISA、ASan/UBSan 及开启泄漏检测。检测结果只覆盖实际运行的测试路径。 |
| 17. 安装 | CMake 安装 `libkuiper.so`、头文件和许可。独立客户端经公开 Build、输入绑定、Forward 和取输出运行，输出 1,000 维并打印 Top-1。依赖系统动态库，API 兼容性受工具链约束。 [安装](../CMakeLists.txt) · [示例](../benchmarks/sdk_example.cpp) |
| 18. 覆盖 | 历史两端四模式 XML 的 385 个唯一用例一致。上游提供 Tensor、Layer、PNNX 和模型覆盖，EdgeInfer 补充输出绑定、槽位、内核、图和量化。此次新增两条图回归。 |

## 3. 历史数据独立复算

| 计量 | x86-64 EPYC 9754 | ARM64 倚天 |
|---|---:|---:|
| Forward 独立 legacy → 综合 P50 | 174.316 → 140.555 ms | 255.986 → 132.666 ms |
| Forward 复用 legacy → 打包 BLAS P50 | 179.749 → 147.955 ms | 256.096 → 132.757 ms |
| 热端到端独立 legacy → 综合 P50 | 183.702 → 133.976 ms | 257.741 → 134.584 ms |
| 独立 legacy → 复用，进程峰值 RSS | 418,184 → 406,196 KiB | 412,220 → 400,332 KiB |

历史源码 `1314736`，GCC 11.4.0 Release，本机编译。每配置三轮，每轮预热 5 次、采样 35 次，P50 合并 105 个样本。脚本固定 CPU，并限制 OpenMP、OpenBLAS、OpenCV 为单线程。Forward 从已绑定的输入开始。热端到端另含读图、预处理、输入绑定和输出检查。模型初始化独立记录。完整的 1,000 维分数每轮只保存最后一次，CSV 每次都记录 Top-1。峰值 RSS 为三个独立进程峰值的中位数。 [基准](FINAL_BENCHMARK.md) · [复算 JSON](runs/independent-audit/historic-recomputed.json)

从官方 160px 验证包重选每类前五张，逐项核对原文件成员、类别索引和 50 个图像哈希。demo 权重的 FP32/INT8 Top-1 准确样本为 33/50、34/50，Top-5 各 45/50，Top-1 预测一致 49/50。定时用回归权重在这批图上均预测 494，两个精度口径都为 0/50，因此它用于回归与计时。 [标签和样本复现](../docs/REPRODUCTION_GUIDE.md) · [精度原始摘要](runs/m6-arm64/accuracy-demo.json)

## 4. 版本复测

原有两台服务器分别构建隔离源码快照 `726bb26`。ARM64 固定 CPU 0，x86 固定 CPU 160，计时口径沿用 M7。与历史样本分开留存。

| v1.0.0 实测设置 | x86-64 Forward P50 | ARM64 Forward P50 |
|---|---:|---:|
| 独立 legacy | 188.042 ms | 259.904 ms |
| 复用 legacy | 181.348 ms | 259.728 ms |
| 再加打包 BLAS | 146.275 ms | 136.425 ms |
| 再加融合 | 142.598 ms | 136.784 ms |
| 再加 INT8 Linear | 144.841 ms | 136.442 ms |

热端到端独立 legacy → 综合在 x86 为 182.607 → 144.846 ms、ARM64 为 261.844 → 138.555 ms。独立 legacy → 复用时，进程峰值 RSS 中位数由 418,016 → 405,716 KiB、412,220 → 400,344 KiB。两台复测主机的 Build 计划为 49 → 17 → 16 槽。独立采集图 trace 两端三帧均为 49 → 40 次 Layer，最终导出的 1,000 个 logits 在各自融合开关前后完全一致。新的 50 张分类复测两端仍为 Top-1 一致 49/50。 [复测摘要](runs/independent-audit/v1-recomputed.json) · [统计与端到端](runs/independent-audit/v1-perf-summary.json)

| 验收项 | x86-64 | ARM64 |
|---|---|---|
| Release legacy／BLAS／AVX2／NEON | 四组各 387/387，全部正常退出 | 四组各 387/387，全部正常退出 |
| ASan＋UBSan＋泄漏检测 | 387/387，退出 0 | 387/387，退出 0 |
| 安装后的独立客户端 | 退出 0，Top-1 为 494 | 退出 0，Top-1 为 494 |

10 个 XML 套件的唯一用例 ID 完全一致，包含两条新增图回归。每台主机的原始 (CSV/JSON/XML)、安装依赖与编译参数随版本归档。记录的源码提交之后只有报告、脚本与复算工具变更。 [x86 原始验收](runs/independent-audit/x86/) · [ARM64 原始验收](runs/independent-audit/arm64/)

## 5. 尚有边界与交付判断

- 交付适用可信、已知格式的静态 FP32 PNNX 视觉图及可选 Linear 低精度。继承的解析接口仍含进程终止错误路径。未对不受信任的模型、并发复用同一 Graph、稳定的跨版本 C++ ABI 做验收。
- 原生 Linux CPU 验证范围为两台设备和所用模型。移动部署、NPU/GPU、功耗和生产并发服务未测。图改写和 INT8 没有稳定的整图延迟独立收益。
- 项目技术证据可用于 C++／Linux 系统开发和端侧 CPU 推理 Runtime 的求职项目。面试准备以可独立解释与复现的范围为准。 [简历核查](RESUME_FACT_CHECK.md) · [推荐项目描述](../docs/FINAL_RESUME_RECOMMENDATION.md) · [P0 自测](../docs/MUST_MASTER_CHECKLIST.md) · [版本复现](../docs/REPRODUCTION_GUIDE.md)
