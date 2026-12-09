# 贡献和证据记录

| 范围 | 来源与当前状态 |
|---|---|
| Tensor、算子注册、PNNX、Runtime、拓扑、静态输出复用、SIMD、BLAS 和上游测试 | KuiperInfer 上游实现，保留历史和许可证。 |
| 基线复现工具 | EdgeInfer 新增运行脚本、基线输入、Forward 与端到端计时探针、样本摘要和环境记录。 [x86 实测](../reports/M0_X86_BASELINE.md) |
| Runtime Profiler | EdgeInfer 新增独立逐次采样、JSON Lines 和统计报告，完成完整输出对照与同机性能测量。 [Profiler 实测](../reports/M1_RUNTIME_PROFILE.md) |
| Runtime 输出存储 | EdgeInfer 修复拓扑重排后的位置绑定，增加生命周期复用和独立分配模式，完成分支、重复 Forward 和存储指标对照。 [存储规划实测](../reports/M2_OUTPUT_STORAGE.md) |
| CPU Kernel 与卷积 | EdgeInfer 新增四种 FP32 GEMM、真实 Conv2d 的组内打包后端、分组 1×1 纠错和缓存去重。 [卷积实测](../reports/M3_CONVOLUTION_KERNELS.md) |
| ARM64 与通用路径 | EdgeInfer 新增 NEON GEMM、标量归一化修复、长点积分段累加和通用回退。在 ARM64 实机完成 Release、Debug、模型回归及 CPU 性能测量。 [原生回归](../reports/M4_ARM64_REGRESSION.md) · [ARM64 实测](../reports/M4_ARM64_MODEL_BENCHMARK.md) |
| 图优化、INT8、SDK | 按实际 commit、数值测试和可复现实验逐项登记。 |

简历输出跟踪实际设计、代码和结果。申请者的独立解释与验证以真实学习记录为准。上游能力以及当前协作产出均明确注明来源。
