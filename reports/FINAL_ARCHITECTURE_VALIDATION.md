# 最终跨架构验证

## 环境与适用范围

x86-64 为 AutoDL AMD EPYC 9754、Ubuntu 22.04、32 个可用逻辑 CPU。ARM64 为阿里云 ECS、Ubuntu 22.04、4 个 vCPU。两端 Release 使用 GCC 11.4.0、OpenBLAS 和本机编译指令。ARM64 构建产生 AArch64 ELF，并在本机运行测试与推理。固定输入、PNNX 参数与权重的 SHA-256 两端一致。 [x86 ELF](runs/m7-x86/elf.txt) · [ARM64 ELF](runs/m7-arm64/elf.txt) · [环境综述](ARM64_ENVIRONMENT.md)

| 验证项 | x86-64 | ARM64 |
|---|---|---|
| FP32 legacy 和打包 BLAS | 原生，两者分别全量测试 | 原生，两者分别全量测试 |
| FP32 AVX2/FMA | 原生向量和长累加测试 | 选择时回退通用分块 |
| FP32 ARM NEON | 选择时回退通用分块 | 本机确认执行 NEON FMA，含 Conv2d 调用路径 |
| INT8 Linear SIMD | 实际分派 AVX2 有符号点积 | 实际分派 DOTPROD，含 `sdot` |
| C++ 安装后调用 | 独立客户端链接安装路径 | 独立客户端链接安装路径 |

最初的上游在 ARM64 上受 x86 专用头文件阻塞，加入最小可移植补丁的上游对照通过 374 项。EdgeInfer 另验证了 ARM64 Debug 和 Release 的 NEON 路径。机器执行了 SDOT 和 SMMLA 的独立能力探针，当前整数 Linear 使用 SDOT。 [构建证据](M4_ARM64_BUILD.md) · [NEON 正确性与实际入口](M4_NEON_CORRECTNESS.md) · [整数指令和权重校验](M6_INT8_QUANTIZATION.md)

## 一致性与回退

相对各自独立输出基线，复用的 1,000 个输出值逐值相同。BLAS 与融合 FP32 路径误差低于 7.3e-7，INT8 Linear 在固定回归模型上约为 0.02220。独立的带标签实验使用相同演示权重和同一批 50 张图，两端的正确数与一致数相同。错误架构的显式 FP32 后端选项在两端均通过通用回退的全量回归。对于预编译二进制，跨 CPU 分发时应使用 `EDGEINFER_NATIVE_ARCH=OFF` 并逐机确认支持的后端。 [最终消融与模型记录](FINAL_BENCHMARK.md) · [最终回归](FINAL_TEST_REPORT.md)
