# M4 ARM64 原生构建

首轮在同一台 AArch64 ECS 实例上构建 `e80f5c6` 的 Release 和 Debug。两种配置均编译并链接成功。Linux `file` 将测试程序识别为 AArch64 PIE，解释器为 `/lib/ld-linux-aarch64.so.1`，将 `libkuiper.so` 识别为 AArch64 共享库。

| 源码 | 配置 | 首轮结果 |
|---|---|---|
| EdgeInfer `e80f5c6` | Release | Ninja 85 步完成，生成 AArch64 测试程序和共享库 |
| EdgeInfer `e80f5c6` | Debug | Ninja 85 步完成，生成 AArch64 测试程序和共享库 |
| 固定上游 `64e9561` | Release | 编译 `convolution.cpp` 时引用了只存在于 x86 的 `x86intrin.h` |

原始上游失败日志留作移植证据。另设上游兼容对照，应用 `simd.cpp` 和 `softmax.cpp` 的标量移植修复，去掉卷积文件未使用的 x86 专用头文件。它继续使用上游计算图、存储分配和卷积实现，以便在 ARM 上观察后续改动的效果。补丁来自固定提交，使用独立源码和构建目录。

CMake 构建使用 `-DBLA_VENDOR=OpenBLAS`，启用开发入口，关闭演示子项目。原生构建沿用 `-march=native`。部署到不同 CPU 之前，应使用 `-DEDGEINFER_NATIVE_ARCH=OFF` 构建。GEMM 的 x86 代码通过架构宏和 AVX2/FMA 特性探测隔离，ARM NEON 分支依赖 ARM 编译宏和 Linux HWCAP，通用分块实现承接回退。

后续在同一环境重新构建 `33e69bd` 的 Release 和 Debug，以及 `64e9561` 的上游兼容 Release。三个构建均完成。上游兼容 Release 执行并通过了 374 个原始测试。

[Release 配置与编译](runs/arm64-native-1/release-build.log) · [原始上游失败日志](runs/arm64-native-1/upstream-build.log) · [修复版 Release 文件架构](runs/arm64-fixed-1/release-elf.txt) · [修复版 Debug 文件架构](runs/arm64-fixed-1/debug-elf.txt) · [上游兼容构建](runs/arm64-fixed-1/upstream-portable-build.log) · [构建脚本](../benchmarks/arm64/build_native.sh)
