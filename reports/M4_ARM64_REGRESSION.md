# M4 ARM64 全量回归

使用固定模型子模块、GCC 11.4 和 OpenBLAS 0.3.20，在原生 ARM64 上执行 GoogleTest。OpenMP 和 OpenBLAS 各限制为单线程。每行统计根据该次执行的 GoogleTest XML。

| 提交 | 构建 | 卷积后端 | 执行 | 通过 | 失败 | 跳过 |
|---|---|---|---:|---:|---:|---:|
| `e80f5c6` | Release | legacy | 380 | 380 | 0 | 0 |
| `e80f5c6` | Release | BLAS | 380 | 380 | 0 | 0 |
| `e80f5c6` | Release | NEON | 380 | 378 | 2 | 0 |
| `e80f5c6` | Debug | NEON | 380 | 378 | 2 | 0 |
| `64e9561` 加 ARM 兼容修复 | Release | 上游卷积 | 374 | 374 | 0 | 0 |
| `33e69bd` | Release | legacy | 380 | 380 | 0 | 0 |
| `33e69bd` | Release | BLAS | 380 | 380 | 0 | 0 |
| `33e69bd` | Release | NEON | 380 | 380 | 0 | 0 |
| `33e69bd` | Debug | NEON | 380 | 380 | 0 | 0 |

首轮两个失败用例是 `convolution5x5x32_stride5x5_padding2` 和 `convolution5x5x32_stride7x7_padding2`。每个点的求和深度为 800，首个失败值分别超过原有绝对误差上限 `1e-4`。修复将 NEON 向量点积分为最多 64 项的部分和，最后合并。尾部用 FP64 累加后将结果写回 FP32。保留原测试和容差，修复后重新执行 14 个套件。

原生回归覆盖 Tensor、输出 Shape 绑定、存储生命周期、残差与多消费者、多轮 Forward、各类卷积、SIMD 尾部和真实模型参考输出。上游无补丁版本未通过编译，其测试计数为空。

[首轮 XML 与日志](runs/arm64-native-1/) · [修复后 Release 和 Debug 原始回归](runs/arm64-fixed-1/) · [GEMM 源码](../source/utils/math/gemm.cpp)
