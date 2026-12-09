# 最终测试报告

## 原生 Release 与安装接口

计时快照 `1314736` 从独立源码目录构建，在 AutoDL x86-64 与阿里云 ARM64 各执行四种卷积选项。修复 PNNX 标量初始化后，`ac6f621` 两台主机再次进行全量回归和安装库验证。后续调整了测试夹具的所有权及一项 Tensor 复制用例的确定性输入，保留原有用例与断言。此处为 M7 历史记录，v1.0.0 的复测和新增用例见 [最终独立审计](FINAL_INDEPENDENT_AUDIT.md)。

| 主机 | Legacy | 打包 BLAS | 显式 AVX2 | 显式 NEON | 安装后 C++ 调用 |
|---|---:|---:|---:|---:|---|
| x86-64 | 385/385 | 385/385 | 385/385 | 385/385（回退） | 返回 1,000 个输出，Top-1=494 |
| ARM64 | 385/385 | 385/385 | 385/385（回退） | 385/385 | 返回 1,000 个输出，Top-1=494 |

原始的安装示例误调用私有 `RuntimeGraph::Init()`，两端均由编译器拦截。示例改为公开 `Build()` 后重新安装、编译、独立运行。运行验证从安装的头文件与共享库构建客户端。 [x86 Release 记录](runs/m7-x86/) · [ARM64 Release 记录](runs/m7-arm64/) · [安装接口示例](../benchmarks/sdk_example.cpp)

## 功能覆盖

| 关键能力 | 验证方法 |
|---|---|
| Shape 绑定与存储所有权 | 双分支异形输出、相同 Runtime 重复执行、销毁图后保留共享输出引用。 [测试](../test/test_runtime/test_output_storage.cpp) |
| FP32 GEMM 与卷积 | 分组 1×1、向量尾部与分块长累加。NEON 在原生 Debug 使用 GDB 复查真实 Layer 路径。 [测试](../test/test_layer/test_gemm.cpp) · [原生日志](M4_NEON_CORRECTNESS.md) |
| 图改写 | 多消费者和不同 Shape 的负例，ResNet18 运行 trace、存储重排和完整 logits。 [测试](../test/test_runtime/test_graph_optimization.cpp) |
| INT8 Linear | 标量参考对照、有符号极值和尾部、逐通道 scale、零与非有限值、bias 与权重更新。 [测试](../test/test_layer/test_int8_linear.cpp) · [有标签结果](M6_INT8_QUANTIZATION.md) |
| 存量项目及报告工具 | PNNX、Tensor、Layer、模型回归共 385 个 C++ 用例，基准和报告工具的 7 个 Python 用例。 [Python 测试](../scripts/tests/) |

## 审计发现

- x86 首轮 ASan/UBSan 带泄漏检测，在 `pnnx::Parameter` 移动构造发现了未初始化的标量字段。默认初始化 bool、int、float，保持数据布局和有效类型字段的读写约定。 [原始 UBSan 日志](runs/m7-x86/sanitizer/asan-ubsan.log)
- 修复后 385 项断言全部通过。退出阶段泄漏检测指向测试夹具的裸分配和 Softmax 参考函数的未使用临时数组。提交 `33ad853` 与 `de9e090` 用图对象和栈对象持有测试数据，并移除参考函数闲置副本。 [x86 修复前的泄漏日志](runs/m7-x86/sanitizer-fixed/asan-ubsan.log)
- ARM64 的独立 `test_tensor.set_data` 复现 192 B 的 `libgomp` 分配。提交 `1e715de` 使用确定性非均匀 Tensor 输入，保持同样的 Shape、复制操作和断言。全量运行仍可在另一处 OpenMP 调用中报告同样大小的分配。 [ARM64 单项复现](runs/m7-arm64/sanitizer-diag/single-test.log)
- 提交 `4a2c9a2` 在测试程序退出前释放 OpenMP 资源。CMake 先检查 `omp_pause_resource_all` 是否可用。两端保留泄漏检测的最终重跑均正常退出。变更只涉及测试入口与构建。 [ARM64 修复前完整日志](runs/m7-arm64/sanitizer-deterministic/asan-ubsan.log)
- 一次增量回归因工作目录缺少相对模型文件而退出。重跑从各自源码根目录启动，保留四种后端的正式结果。
- 源码走查核对存储槽持续期、图输出保活、向量尾部、权重缓存刷新、指令集回退以及累加范围。未进行系统性 TSan、Valgrind 或不受信任输入的健壮性测试。 [已知限制](FINAL_LIMITATIONS.md)

| 诊断环境 | 测试断言 | 退出状态 | 证据 |
|---|---:|---:|---|
| x86-64，ASan + UBSan，开启泄漏检测 | 385/385 | 0 | [最终日志](runs/m7-x86/sanitizer-accepted/asan-ubsan.log) |
| ARM64，ASan + UBSan，开启泄漏检测 | 385/385 | 0 | [最终日志](runs/m7-arm64/sanitizer-accepted/asan-ubsan.log) |
| ARM64，早期诊断，关闭泄漏检测 | 385/385 | 0 | [过程记录](runs/m7-arm64/sanitizer-diag/asan-ubsan-no-lsan.log) |
