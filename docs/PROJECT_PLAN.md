# EdgeInfer 项目计划

## 交付目标

在保留 KuiperInfer 上游历史的基础上，开发和验证两项框架内部改进。优先完成 Runtime Tensor 内存生命周期与存储规划，以及一个实际 Layer 使用的 CPU Kernel 后端。Profiling 为选点和对照提供数据。候选方向依据 [上游审计](UPSTREAM_AUDIT.md) 和 [设计决策](DESIGN_DECISIONS.md)。

## 里程碑与验收

| 阶段 | 工作 | 验收条件 |
|---|---|---|
| M0 环境、审计和原始基线 | 固定上游和模型版本，读取实际源码，建立 Linux x86_64 Release 基线 | 原始构建、存量测试、ResNet18 数值检查、端到端和 Forward CSV、算子 JSON、进程 RSS 与环境元数据 |
| M1 Profiler | 复用现有计时入口的调用位置，设计每次执行独立、默认关闭的采样器和输出 | CSV／JSON 记录节点、类型、Shape、耗时与次数，保留热点及内存统计口径。比较关闭状态与 M0 |
| M2 Runtime 内存 | 按 operand 身份绑定元数据，验证最后使用、外部输入和输出、共享存储，再迭代复用方案 | 线性、分支、多消费者、混合 Shape 和重复 Forward 测试。报告独立存储、保留容量、RSS 和输出误差 |
| M3 CPU Kernel | 按 M1 热点选卷积或 Linear 接入点，朴素、循环重排、分块和 SIMD 实现可切换 | 尾部、分组、不同 Shape 与数值测试。分别对比朴素实现、OpenBLAS 和整图，保留通用回退 |
| M4 ARM64 与 NEON | 架构识别、通用实现、NEON 和 x86 AVX2／FMA 选择 | 原生 ARM64 Linux 构建、功能和实测数据。交叉编译与真机分别记录 |
| M5 计算图优化 | 对照转换器、公开模型和运行时，选一项有价值的合法 Pass | 测结构、依赖、输出误差和运行收益，记录适用范围 |
| M6 INT8 | 先做一个算子参考路径，量化、INT32 累加和重新量化，再按数据做校准对照 | 核对绝对／平均误差、任务指标、延迟、模型大小和内存。说明真正执行的数据类型 |
| M7 SDK 与交付 | Engine／Model／Session、C/C++ API、可安装构建、示例和完整文档 | 资源和异常边界通过测试。交付架构、实测、可复现流程、贡献、A/B 中英文项目经历与学习面试材料 |

M0 至 M4 优先。M5 至 M7 按经过验证的核心模块和实际收益推进。M7 准备 `RESUME_CPP_CN.md`、`RESUME_AI_INFRA_CN.md` 和两份相应英文版。学习材料包括 `LEARNING_ROADMAP.md`、`SOURCE_CODE_GUIDE.md`、`INTERVIEW_GUIDE.md` 与 `PROJECT_PRESENTATION.md`，提供 30 秒、1 分钟、3 分钟和 5 分钟讲述稿，引用实际源码和实验记录。

## 性能数据规则

同一设备、模型、输入、精度、线程、优化级别和计时范围做多轮对照。记录 CPU、指令、亲和性、编译器依赖、预热采样和构建参数。保存 Mean、P50、P95、P99、离散程度、峰值内存、吞吐与数值检查。延迟下降用 `(baseline - optimized) / baseline`，加速比用 `baseline / optimized`。BLAS 微基准和端到端性能各自出图，进程 RSS 与活跃 Tensor 字节独立记录。
