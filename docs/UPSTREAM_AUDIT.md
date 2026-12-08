# KuiperInfer 上游源码审计

## 版本与取舍

2026-12-08 克隆完整历史，`upstream` 指向 KuiperInfer。以 `64e9561b505431ce0720c800296e2c60e15bebae` 固定视觉主树。该提交包含 2024 年的 PNNX 解析更新和后续说明更新。`tmp` 已检出主树指定的 model_zoo `1e2dafaba60d183d4a5c946a40e3d4570cf01a21`。`demos/kuiper_llama` 为独立演示，视觉基线使用主树 CPU 路径。 [KuiperInfer 固定版本](https://github.com/zjhellofss/KuiperInfer/tree/64e9561b505431ce0720c800296e2c60e15bebae) · [模型资源说明](../THIRD_PARTY_NOTICES.md)

| 参考 | 使用范围 |
|---|---|
| KuiperInfer | 实际研发底座，图、Tensor、算子和测试可直接追踪，沿用其公开历史。 |
| ncnn | 参考移动端内存分配器和 ARM 路径。 [ncnn 分配器](https://github.com/Tencent/ncnn/wiki/custom-allocator) |
| MNN | 参考端侧多后端和执行机制。 [MNN](https://github.com/alibaba/MNN) |
| ONNX Runtime | 参考执行提供程序和异构后端边界。 [Execution Providers](https://onnxruntime.ai/docs/execution-providers/) |
| OpenBLAS、PyTorch | BLAS 是性能对照。PyTorch 可生成有版本与输入记录的参考输出。 [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) · [PyTorch](https://github.com/pytorch/pytorch) |
| Google Benchmark、GoogleTest | 复用上游运行和测试入口。 [Google Benchmark](https://github.com/google/benchmark) · [GoogleTest](https://github.com/google/googletest) |

## 实际模块与边界

| 模块 | 已确认的实现 | 可验证的问题 |
|---|---|---|
| Tensor、形状与所有权 | `Tensor<T>` 用 `arma::Cube<T>` 存储，Tensor 原始维度和实际 Cube 形状分开。`raw_ptr` 和 `matrix_raw_ptr` 返回连续存储指针。地址构造创建借用视图。 | 编写不同逻辑形状、尾部、别名和所有者销毁顺序测试。 [Tensor 头文件](../include/data/tensor.hpp#L34) · [实现](../source/data/tensor.cpp#L27) |
| 解析与注册 | `Graph::load` 从 PNNX 读图， `RuntimeGraph::Init` 读取 `attribute`、`params` 及输入输出栈。`LayerRegisterer::RegisterCreator` 按类型注册。 | 现有 Runtime 按生产者名称找输入，输出只有一组；关注真实需要的静态输入形状。 [解析](../source/runtime/pnnx/ir.cpp#L805) · [运行时](../source/runtime/runtime_ir.cpp#L46) · [注册](../source/layer/abstract/layer_factory.cpp#L30) |
| 执行顺序与内存 | `CreateNodeRelation` 构建依赖，反向 DFS 给出拓扑顺序和最后消费位置。`InitOperatorInput` 预建引用槽，`InitOperatorOutput` 按同元素数量及活跃区间搜索旧输出。`PropagateLayerOutputs` 复制引用。 | 输出初始化以 `pnnx_operators[i]` 的元数据对应排序后的 `operators[i]`，存在节点错配风险。容量匹配和借用指针需要覆盖分支与输出生命周期。 [拓扑](../source/runtime/runtime_ir.cpp#L376) · [输出初始化](../source/runtime/runtime_op.cpp#L100) |
| 静态样本核验 | 批量 1 和 8 的 ResNet18 均有 51 节点、58 条去重生产者／消费者边及 8 个多消费者节点。以源代码 DFS 次序静态复算，9 个节点位置发生变化，这 9 个位置原始和排序后的输出 Shape 一致。MobileNet 224 样本为 124 节点、138 边、15 个多消费者，节点次序一致。 | 生成混合 Shape 分支测试验证风险是否构成运行时失败。静态核查提供候选测试，不据此认定原模型推理失败。 [批量 1 模型参数](../tmp/resnet/resnet18_batch1.param) |
| Conv、Linear、Workspace | `BaseConvolutionLayer::Forward` 可按 batch 和 groups 并发。`ConvIm2Col` 常规路径构造临时矩阵，1×1 特例借用输入，`ConvGEMMBias` 按输出通道调用 Armadillo 乘法。`LinearLayer::Forward` 有权重和输入矩阵视图。 | 先测重复 Workspace 分配，再分辨按组打包合并乘法与自研 GEMM 的收益。OpenMP 线程和 BLAS 线程要分别记录。 [Conv](../source/layer/details/convolution.cpp#L83) · [Linear](../source/layer/details/linear.cpp#L63) |
| 计时和基准 | `Forward(true)` 调用全局计时收集器，以毫秒汇总并跳过零毫秒条目。`bench_kuiper` 有卷积微基准和 ResNet18 Batch 8／16 Forward。 | 进阶 profiler 保留每帧样本、Shape、失败状态与独立上下文。Google Benchmark 聚合时间不能直接作为逐帧 P95。 [计时器](../source/utils/time/time_logging.cpp) · [算子](../bench/bench_conv.cpp) · [整图](../bench/bench_resnet.cpp) |
| 正确性与平台 | `test_kuiper` 直接从源码根运行，含 Tensor、算子、运行时和模型用例。ResNet18 Batch 1 用 `tmp/resnet/1.csv` 且逐元素阈值 5e-6。CMake 默认 `-march=native`，存在 x86 SIMD 及 MSVC 配置。 | 原生 ARM64 支持须以实际编译与运行验收。迁移时先定位编译宏，再分别验收通用实现和 NEON。 [测试](../test/test_net/test_classify_net.cpp) · [构建](../CMakeLists.txt) |
| 量化与图优化 | PNNX 样本含 `convbn2d_*` 节点，ResNet18 图未逐层保留原始 BatchNorm。主树 `IsQuantizeOp` 为占位，Float32 输入初始化和输出检查真实限制了完整 INT8 执行。 | 后续选择转换产物仍存在且能验收益的一项优化。先建立整数累加参考，识别真正执行路径的数据类型。 [量化入口](../source/runtime/runtime_ir.cpp#L44) · [数据类型检查](../source/runtime/runtime_op.cpp#L42) |

## 构建条件

原始 CMake 以 C++17 构建 `kuiper`、`test_kuiper`、`bench_kuiper`。依赖 OpenMP、Armadillo、BLAS/LAPACK、glog、Google Benchmark，开发模式另需 GTest。OpenCV 用于应用级探针。主树 CMake 还枚举未提交的空路径 `source/utils/math`，基线脚本在归档快照创建该空目录，编译使用固定上游 Git 对象。 [上游 CMake](../CMakeLists.txt) · [基线脚本](../scripts/run_baseline.py)
