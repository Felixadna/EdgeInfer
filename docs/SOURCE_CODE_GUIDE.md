# EdgeInfer 源码学习手册

建议先跑一次 [构建与推理](../README.zh-CN.md)，再从实际调用处往里读。每章的验证任务都能在固定模型和现有测试中复现。项目范围与上游代码逐项记录在 [贡献说明](CONTRIBUTIONS.md)。

## 1. 推理引擎和开源底座

`RuntimeGraph` 负责加载、构建和执行。KuiperInfer 提供读取 PNNX、注册 Layer、Tensor 运算和 FP32 算子。EdgeInfer 的主要变化位于输出存储规划、卷积后端、采样、跨架构实现、图改写和整数 Linear。公开模型固定在独立子模块，主树以 `64e9561` 为上游对照。

从 [C++ 示例](../benchmarks/sdk_example.cpp) 跟进 [Runtime](../source/runtime/runtime_ir.cpp) 的构造、`Init`、`Build`、`set_inputs`、`Forward` 和 `get_outputs`。画出 Model 文件、Layer 和 Tensor 的所有权。面试练习可以逐个解释销毁 `RuntimeGraph` 后仍持有输出引用的条件。用 [输出存储测试](../test/test_runtime/test_output_storage.cpp) 检查自己的解释。

沿示例逐行做一次最短调用。记下创建模型、Build 建图、设置输入、Forward 和取得输出五处断点的实际对象。固定输入的示例应得到长度 1,000 的输出，若更改 input 名称，先检查参数文件的 operand 名，再查看 `set_inputs` 的断言。

## 2. PyTorch、PNNX 与模型文件

固定模型的参数文件包含节点类型、入边和出边、超参数、权重 Shape。二进制容器保存权重数据。`pnnx::Graph::load` 把两类文件对应到 `Operator`、`Operand` 和 `Attribute`。Runtime 依照名称、类型和输入顺序建立对象。ResNet18 文件中的 `convbn2d_*` 是已折叠的卷积。

读 [PNNX 解析器](../source/runtime/pnnx/ir.cpp)，在模型参数文件找到第一层 7×7 卷积和末端 Linear，核对输入、输出、stride 和 bias 再解释 Tensor Shape。面试追问是 Shape 写在 operand 上的意义，以及为什么运行期 Convert Pass 要先核对已有折叠。运行 [M0 固定模型命令](GITHUB_PUBLISH_GUIDE.md) 校验参数和权重哈希。

练习将第一层权重的 `[out_channels, in_channels, kh, kw]` 粗略展开成 `out_channels × (in_channels × kh × kw)`，然后在 `load_parameter` 与构造卷积处分别确认超参数与权重来自哪里。对比演示权重和回归权重的文件哈希。两者参数文件相同，验证集精度表现不同。

## 3. Tensor、Shape、布局和 Buffer

`Tensor<float>` 使用 Armadillo Cube。通道为 slice，矩阵为列主序。元素偏移为 `channel * rows * cols + col * rows + row`。`raw_shapes()` 记录外部维度语义，包括二维和一维模型输出。借用的矩阵视图要确保底层存储活到最后一次访问。

读 [Tensor 实现](../source/data/tensor.cpp) 的构造、`Fill`、`raw_ptr` 和 `Reshape`。用一个 2×3 验证行主序输入转换到列主序后的六个偏移，对照 [Tensor 测试](../test/test_data/test_tensor.cpp)。面试可解释输入 Buffer 可以借用的条件以及错误 stride 会如何表现。

把小矩阵填成 `[[1,2,3],[4,5,6]]`，按列主序预期原地址为 `1,4,2,5,3,6`。再试 `Reshape` 中保留或重排顺序的选择。把布局视图借用和 owning Tensor 画成两个框，说明哪一方负责分配，哪一方负责最后一次释放。

## 4. RuntimeGraph、拓扑和 Forward

`Init` 转换 PNNX 节点，`CreateNodeRelation` 绑定消费者和实例化 Layer，`ReverseTopoSort` 给出执行顺序和消费的最后位置。v1.0.0 让所有 DFS 起点共用编号，保证多路输入汇合顺序。输入和输出通过共享引用传播，同一 operand 可以出现在多个有序参数位置。Forward 逐节点执行，Profiler 使用相同的执行路径采集节点耗时。

在 [运行时实现](../source/runtime/runtime_ir.cpp) 比较 `Forward` 和 `ForwardWithProfile`，用 trace 查第一层和最后一层。以一处分支为例验证依赖边顺序。面试追问可独立修改一个输入并复用同一模型时，哪些 Buffer 会被覆盖以及为何一个会话应串行调用。

调试时用 `break kuiper_infer::RuntimeGraph::Build()` 并查看节点和边。选定固定输入，比较采样开关中的输出 Shape 和首末两个 Layer 的顺序。可选的层内计时应挂在执行点，不能用节点构造顺序代替实际执行顺序。

## 5. 双分支 Shape 绑定修复

固定上游在拓扑重排后按数组位置取输出 Shape。两条独立分支的相对次序发生变化后，MaxPool 和 ReLU 会读到另一条分支的尺寸。EdgeInfer 用唯一算子名称关联原始 PNNX 节点，取节点的单个输出 operand，再按实际执行顺序规划。

读 [运行时输出初始化](../source/runtime/runtime_op.cpp) 和 [分支参数文件](../test/fixtures/branched_relu_pool.param)。手算 4×4 输入经过两条分支得到 2×2 和 4×4，执行 `--gtest_filter=test_output_storage.reordered_branches_use_their_own_shapes`。面试可说明把索引映射到 PNNX 身份如何同时保留原输出顺序和运行时重排。

按节点名重新查找保留了模型 Shape 与输出的关联。在测试中交换两条分支的声明顺序，验证 `pnnx_output_0` 返回的两个输出仍遵守模型契约。再跑 `test_output_storage.merge_waits_for_both_input_paths` 和 `test_output_storage.shares_one_binding_across_repeated_input_positions`，分别检查拓扑和绑定在真实 Forward 生效。 [审计回归](../reports/FINAL_INDEPENDENT_AUDIT.md)

## 6. Tensor 生命周期和共享存储

规划器记录每个输出的生产位置与最后消费位置。相同 Shape 的输出在前驱消费完成后可借用同一拥有者。Graph 输出延长到图结束，输入由调用方提供。多个 Tensor 通过共享存储拥有者延长生命周期。

读 [存储规划接口](../include/runtime/output_storage_plan.hpp) 及 [`PlanOperatorOutput`](../source/runtime/runtime_op.cpp)，画出两条残差边分别延长哪个输出区间。运行 [重复 Forward 测试](../test/test_runtime/test_output_storage.cpp) 并确认 Graph 销毁后的保留引用可读。面试要区分共享对象的寿命和下一轮 Forward 对共享内容的覆盖。

画一个含残差的四节点时间线。若输出 A 在第 0 层生成，第 1 层与第 3 层读取，第 3 层完成前不能给 B 复用。把第 3 层前移或给 A 标为图输出，比较存储槽变化。可用全独立模式检验选择复用所依赖的契约。

## 7. ResNet18 的 49 个缓冲区减为 17 个

原始对照为每个有效输出分配独立存储。规划器对类型、Shape 和 Batch 相同的候选复用，按最后使用位置判断。ResNet18 的 49 路输出有 32 路复用已有槽，实际拥有存储的槽为 17 个。

从 [M2 记录](../reports/M2_OUTPUT_STORAGE.md) 取出两组规划数据，使用 `OutputStorageMode::Independent` 重跑 [存储微基准](../bench/bench_output_storage.cpp)。研究同 Shape 的候选仍有消费者时如何跳过。面试可画出有三个并行消费者的反例，说明排队等到最后使用点可以保护什么数据。

从 `OutputStorageStats` 同时读取 `planned_outputs`、`storage_slots` 两个值。用独立模式时应看到二者同为 49，用复用时应看到 49 与 17。若临时关掉规范的同 Shape 条件，先推演形状冲突和数据覆盖，再在负例里观察失败。

## 8. 内存计划与进程测量

预留输出容量是所有计划槽的 FP32 有效载荷。逻辑活跃输出、进程 RSS、权重、输入、线程栈和 im2col Workspace 使用各自的统计口径。复用前后，预留量从 22,988,704 B 变为 10,946,464 B。ARM 同机纯复用进程峰值 RSS 从 412,120 KiB 变为 400,244 KiB。

在 [ARM 模型报告](../reports/M4_ARM64_MODEL_BENCHMARK.md) 找到 `storage-*.json` 和 `*.rss.txt`，用相同输入、CPU 和线程复现。面试练习要回答为何把 52.38% 写成进程节省会误导，以及何种测量能看出层内可复用 Workspace 的收益。

计算 `(22,988,704 - 10,946,464) / 22,988,704` 得到 52.38%。随后用 `time -v` 的 `Maximum resident set size` 算同机 RSS 相对差。若只改一个分配策略，分别用模型固定负载和较小负载采样，检查分配收益是否被权重和 Workspace 占比掩盖。

## 9. Conv2d、im2col 和 GEMM

`ConvIm2Col` 将卷积窗口展开为矩阵，输出空间位置和通道分别对应数学矩阵的维度。常规窗口需要填充与复制，满足 stride、dilation、kernel 和 padding 约束的 1×1 卷积可以直接借用输入。分组从各自的通道偏移取输入和权重。

读 [卷积实现](../source/layer/details/convolution.cpp) 的 `ComputeOutput` 和 `ConvIm2Col`，手算 2 通道 3×3 输入和 2×2 核的一个 im2col 位置。选一个分组 1×1 测试只改第二组输入，验证第一组完全一致。面试可区分 Dense GEMM 加速与真实卷积整体开销。

固定单输出通道和单位 stride，把手算的输入窗口按源码的实际顺序拼成一行，再与同样顺序的权重列做点积。改成 1×1 后，沿调用链区分直接视图与普通展开，查看哪些前提失效会回到通用路径。

## 10. 打包 BLAS 与权重缓存

原路径按输出通道调用矩阵乘法。打包路径在构建时将同组权重排成 K×N 矩阵，每组调用一次 BLAS。初始化仅生成当前后端需要的布局。运行时根据输入是否已为所需布局选择数学库表达式，再按输出通道加 bias。

读 [卷积初始化和派发](../source/layer/details/convolution.cpp)。在同一个 ResNet18 进程配置中分别设置 `EDGEINFER_CONV_KERNEL=legacy` 与 `blas`，比较 [M3](../reports/M3_CONVOLUTION_KERNELS.md) 的微基准、Forward 与 RSS。面试可说明为何省去多个 GEMV 的包装开销会改变总延迟，何时一次打包的构建成本值得承担。

检查组数从 1 变为 2 时，`group` 的输入偏移怎样改变。比较创建多个输出列视图和预先保存组内 K×N 矩阵的初始化成本。改一次权重构造消息，确认两个缓存模式分别只准备运行时要用的数据。

## 11. SIMD、AVX2、FMA 与 NEON

AVX2 每次处理 8 个 FP32 行，NEON 处理 4 个。矩阵为列主序，相邻元素能连续读出。列小块重用 A 的向量。`Gemm` 处理行尾、列尾和零深度。长点积以 64 项为上限累加部分和，尾部提高累加精度。原 ARM 回归以两项 800 深度卷积暴露累加误差。

从 [GEMM 源码](../source/utils/math/gemm.cpp) 跟到 [测试](../test/test_layer/test_gemm.cpp) 和 [NEON 统计](../reports/M4_NEON_BENCHMARK.md)。试算 3 行 5 列如何处理尾部。面试需要解释 FMA 的舍入语义、通用分块与 OpenBLAS 的比较，还要能定位为何某个优化的矩阵微基准快而整模型慢。

取 K=65，手算第一个 64 项块及最后一项如何加到 FP32 输出。对比一次长 FP32 累加与多个块的顺序。ARM 参考矩阵的 P50 为分块 17.130 ms、NEON 15.377 ms、OpenBLAS 5.747 ms，明确数值测试通过与选择默认后端是两个结论。

## 12. x86 与 ARM64 的构建和派发

编译时宏隔离架构专用 Intrinsics，运行时检查 CPU 能力。x86 使用 builtin 检查 AVX2 与 FMA，Linux ARM 读取 HWCAP。独立 ELF、交叉编译 QEMU、原生 CPU 测试和模型层调用栈各自提供一种证据。构建机本地指令集优化与便携发布是两个构建配置。

读 [实机环境](../reports/ARM64_ENVIRONMENT.md)，在 ARM 上查看 `file`、`lscpu`、`perf stat` 和调试器命中 `vfmaq_n_f32` 的记录。复现一个 `-DEDGEINFER_NATIVE_ARCH=OFF` 构建。面试问题应包括 HWCAP 暴露了什么，以及为何不能直接把两台不同微架构机器的时延差归因于某个内核。

关闭原生编译选项后分别强制 `EDGEINFER_CONV_KERNEL=avx2` 和 `neon`。预期不匹配架构走通用分块。将反汇编出现某条指令、CPU 支持该指令、真实推理调用命中该分支作为三个独立核对项。

## 13. 单消费者 Conv2d–ReLU 改写

基线 PNNX 图已折叠 Conv-BN。改写检查静态 FP32 Shape 和唯一消费者，保留后 ReLU operand，删除两个动作之间的中间边。在卷积输出上使用原 ReLU 实现，随后重新规划所有输出。读取原值的残差或另一个消费者会阻止融合。

读 [Pass](../source/runtime/graph_optimization.cpp)、[卷积尾处理](../source/layer/details/convolution.cpp) 和 [负例与真实图测试](../test/test_runtime/test_graph_optimization.cpp)。对照 [M5](../reports/M5_GRAPH_OPTIMIZATION.md) 的改写前后 trace，定位消失的九个 Layer。面试可追问保护模型输出的条件，以及适合保留为可选项的依据。

画 Conv 输出同时连 ReLU 和残差读取的负例。选择保持两节点，或者生成保留原值的额外 Buffer。验证现有规则选择了前者。拿 M5 的 49 和 40 次执行与 17 和 16 个槽位对比，说明删节点数和删槽位数为何不同。

## 14. INT8 Linear 和精度评估

权重逐输出通道量化，激活动态逐行量化，均采用对称尺度。点积走实际 signed INT8 乘法和 INT32 累加，结果乘两个尺度回到 FP32，再应用 bias。AVX2、DOTPROD 和标量共用整数正确性对照。K 的上限按最坏单项乘积和 INT32 范围确定。

从 [整数实现](../source/utils/math/int8_linear.cpp) 读到 [Linear 集成](../source/layer/details/linear.cpp)。手算 3 维输入与两列权重，验证量化、累加、反量化、零行和非有限值回退。面试可解释测试子集上的 Top-1、Top-5 和输出误差分别表示什么，以及有 FP32 权重保留时怎样报告约 75% 的量化载荷差异。

用激活 `[0,1,-1]` 与权重 `[2,-1,0]` 手算 scale、round 后的整数点积和反量化值，再用算子用例覆盖零 scale 与尾部。对比实测的单层微秒数据和固定模型 130 ms 以上的整图时间，判断一个末端算子能贡献多少总延迟。

## 15. 测试、Sanitizer 和性能分析

GoogleTest 覆盖架构、尾部、图依赖、复用和量化。M4 保留首轮失败和修复后的完整 XML，M5 使用逐值对照，M6 用可人工验证的整数参考。ASan、UBSan 与测试日志用于定位内存和未定义行为。Benchmark 采样固定模型、输入、运行轮次和亲和性。

读 [最终验证入口](../benchmarks/run_final_validation.sh) 与 [Sanitizer 构建](../benchmarks/run_sanitizers.sh)。先用独立 Layer 测试缩小问题，再对真实模型检查相同路径。面试练习可以分别解释稳定性波动、RSS 的解释边界和一次单测偶发失败应怎样查明。

可用 `build/test/test_kuiper --gtest_filter='test_gemm.*:test_graph_optimization.*:test_output_storage.*'` 快速检查重点，再跑全量。阅读 UBSan 在 Parameter 移动时遇到未初始化字段的堆栈，以及 LSan 指向测试对象分配行的证据，分别说明初始修复和所有权修复。

## 16. 项目边界和后续方向

公开模型以 CPU FP32 推理为主。INT8 验证对象为 Linear，网络其余层使用原精度。当前会话持有可变的输入、输出和工作空间，调用方应在不同 Session 中隔离并行任务。共享库和 C++ 示例适用于固定上游解析器支持的模型。

复查 [最终限制](../reports/FINAL_LIMITATIONS.md)，列出一项从实测热点出发的优化和一个能证伪的基线。面试可以讨论从 ConvWorkspace 到内存分配器的设计方向，或从单层 INT8 扩展到整图所需的 dtype 传播、校准和误差分析。

选择一个后续实验并写下可被否定的目标。例如只复用 `ConvIm2Col` Workspace，先记录当前复用开关、相同输出和峰值 RSS，再加 Workspace 最大容量记录。现有证据可支持 Linux CPU 静态视觉图，移植到移动硬件前应重新定义正确性、功耗和延迟验收。
