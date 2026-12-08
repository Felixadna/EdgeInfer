# M4 ARM64 兼容性验证

自研 GEMM 增加 AArch64 NEON/FMA 后端，处理行尾部和列尾部。卷积通过 `EDGEINFER_CONV_KERNEL=neon` 调用此后端。目标机器缺少对应 SIMD 指令时使用分块实现。

## 已验证的指令路径

在 EPYC x86-64 实例上，使用 GCC 11.4.0 将独立 GEMM 检查程序交叉编译成 AArch64 静态 ELF，并使用 QEMU 6.2.0 执行。输入为有符号 FP32，矩阵形状为 `133×71` 和 `71×19`。NEON 路径可用，和朴素实现的最大绝对误差为 `1.19209e-06`。在关闭 AVX2 和 FMA 的 x86-64 QEMU CPU 模式下，指定 AVX2 或 NEON 均执行分块回退，两条路径与朴素结果的最大绝对误差均为 0。

~~~bash
aarch64-linux-gnu-g++ -std=c++17 -O3 -fno-tree-vectorize -ffp-contract=off \
  -static -Iinclude source/utils/math/gemm.cpp benchmarks/arm64/gemm_smoke.cpp \
  -o /tmp/edgeinfer-gemm-aarch64
qemu-aarch64 /tmp/edgeinfer-gemm-aarch64
~~~

## x86-64 通用构建回归

`-DEDGEINFER_NATIVE_ARCH=OFF` 的首次回归复现了三项 Softmax 和两项 YOLO 数值失败。修复重新初始化标量激活下标，执行 Softmax 标量归一化，并在标量尾部使用标准库指数函数。通用 x86-64 构建通过 380 个测试，选择 NEON 后端的四个重点用例也通过了分块回退。x86-64 本机构建的原路径和打包 BLAS 各通过 380 个测试。 [交叉编译、回退与回归日志](runs/portable-final/)

## 原生 ARM64 验收

需要可访问的原生 AArch64 Linux 和该架构的 Armadillo、OpenBLAS、GoogleTest、glog、Benchmark。验收包括构建整个 Runtime、运行完整回归、比较同一模型的输出，并在真机上测量 Forward、卷积和内存。QEMU 记录用于确认指令与数值行为。原生 ARM64 的时延、吞吐和内存结果待测。
