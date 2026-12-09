# 贡献和证据记录

| 范围 | 来源与当前状态 |
|---|---|
| Tensor、算子注册、PNNX、Runtime、拓扑、静态输出复用、SIMD、BLAS 和上游测试 | KuiperInfer 上游实现，保留历史和许可证。 |
| 基线复现工具 | EdgeInfer 新增运行脚本、基线输入、Forward 与端到端计时探针、样本摘要和环境记录。 [x86 实测](../reports/M0_X86_BASELINE.md) |
| Runtime Profiler | EdgeInfer 新增独立逐次采样、JSON Lines 和统计报告，完成完整输出对照与同机性能测量。 [Profiler 实测](../reports/M1_RUNTIME_PROFILE.md) |
| Runtime 输出存储 | EdgeInfer 修复拓扑重排后的位置绑定，增加生命周期复用和独立分配模式，完成分支、重复 Forward 和存储指标对照。 [存储规划实测](../reports/M2_OUTPUT_STORAGE.md) |
| CPU Kernel 与卷积 | EdgeInfer 新增四种 FP32 GEMM、真实 Conv2d 的组内打包后端、分组 1×1 纠错和缓存去重。 [卷积实测](../reports/M3_CONVOLUTION_KERNELS.md) |
| ARM64 与通用路径 | EdgeInfer 新增 NEON GEMM、标量归一化修复、长点积分段累加和通用回退。在 ARM64 实机完成 Release、Debug、模型回归及 CPU 性能测量。 [原生回归](../reports/M4_ARM64_REGRESSION.md) · [ARM64 实测](../reports/M4_ARM64_MODEL_BENCHMARK.md) |
| 图优化 | EdgeInfer 新增单消费者 Conv2d–ReLU 改写。复用原 ReLU、重新规划图依赖和存储，核验 ResNet18 和多消费者分支。 [M5 实测](../reports/M5_GRAPH_OPTIMIZATION.md) |
| INT8 Linear | EdgeInfer 新增逐通道权重打包、动态激活量化、INT32 累加和本机整数指令分派。提交 `0e46b89`、`abd6926`。 [M6 实测](../reports/M6_INT8_QUANTIZATION.md) |
| 安装交付与最终审计 | EdgeInfer 新增共享库安装、独立 C++ 示例和跨架构回归脚本，检查上游 PNNX 参数的标量初始化。提交 `1314736`、`ac6f621`。 [最终试验](../reports/FINAL_TEST_REPORT.md) |

简历输出跟踪实际设计、代码和结果。申请者的独立解释与验证以真实学习记录为准。上游能力以及当前协作产出均明确注明来源。
