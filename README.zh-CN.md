# EdgeInfer — 面向端侧 AI 的轻量级推理引擎与 Runtime 性能优化

EdgeInfer 基于 KuiperInfer 的 C++17 CPU 运行时。固定上游提交 `64e9561b505431ce0720c800296e2c60e15bebae`，沿用 PNNX 解析器、Tensor 数据结构、算子注册与多数 Layer，保留原始历史、许可和作者声明。 [English README](README.md) · [上游说明](README.kuiperinfer.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

- 修复拓扑重排后的输出 Shape 绑定、多输入拓扑顺序及重复操作数绑定，按消费者最后使用点复用有所有权的 FP32 输出存储。
- 新增 Layer 级 Profiling、卷积权重打包和 OpenBLAS 后端，加入标量分块、x86 AVX2/FMA 与 ARM NEON 路径。
- 对满足静态 FP32 Shape 且只有一个消费者的 Conv2d–ReLU 做可选图改写，ResNet18 执行 Layer 由 49 降至 40，固定输入的 1,000 个输出分数一致。
- 末端 Linear 提供可选 INT8 路径。使用逐通道权重 scale、动态激活量化、INT32 累加，按 CPU 能力选择 AVX2、ARM DOTPROD 或标量点积。 [贡献范围和提交](docs/CONTRIBUTIONS.md) · [架构图](docs/ARCHITECTURE.md)

| 固定模型和单线程实验 | 结果 |
|---|---|
| 只开启输出复用 | 49 → 17 个存储槽，预留输出空间减少 52.38% |
| x86-64 同机最终对照 | ResNet18 Forward P50 188.04 → 144.84 ms |
| ARM64 同机最终对照 | ResNet18 Forward P50 259.90 → 136.44 ms |
| Conv2d–ReLU 图改写 | 49 → 40 次 Layer 执行，固定输入的 1,000 项输出一致 |
| 50 张有标签样本，使用上游演示权重 | INT8 Linear 与 FP32 的 Top-1 预测一致 49/50 |

上表为 v1.0.0 复测。两种架构分别在同一台主机上完成单线程对照，每种设置采集 105 个样本，整图收益主要来自打包 BLAS。52.38% 衡量预留输出空间。49/50 衡量预测一致性。两端四种卷积设置各通过 387 项回归，安装后的 C++ 客户端和带泄漏检测的 ASan／UBSan 也已验证。 [性能、图表和 CSV](reports/RELEASE_BENCHMARK.md) · [验证边界](reports/FINAL_LIMITATIONS.md)

## Ubuntu 构建与使用

~~~bash
sudo apt-get install build-essential cmake git python3 time \
  libarmadillo-dev libopenblas-dev liblapack-dev libgoogle-glog-dev \
  libgtest-dev libbenchmark-dev libopencv-dev
bash scripts/fetch_models.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBLA_VENDOR=OpenBLAS
cmake --build build --parallel 4
OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 build/test/test_kuiper
cmake --install build --prefix "$PWD/install"
~~~

可移植构建用 `-DEDGEINFER_NATIVE_ARCH=OFF`。可用 `EDGEINFER_CONV_KERNEL=blas` 选择打包 BLAS，用 `EDGEINFER_LINEAR_KERNEL=int8` 选择 INT8 Linear。C++ 调用方用 `GraphOptimization::ConvRelu` 显式请求 Conv2d–ReLU 改写。 [从 Git 检出复现](docs/GITHUB_PUBLISH_GUIDE.md) · [独立 C++ 示例构建命令](README.md#build-and-run-on-ubuntu)

## 继续阅读

[源码学习手册](docs/SOURCE_CODE_GUIDE.md) · [学习路线](docs/LEARNING_ROADMAP.md) · [面试指南](docs/INTERVIEW_GUIDE.md) · [项目介绍](docs/PROJECT_PRESENTATION.md)

当前实测覆盖原生 Linux x86-64 与 ARM64 CPU 上的可信静态 PNNX 视觉图。INT8 实现范围为 Linear。移动硬件、NPU／GPU 和并发部署有待独立验证。项目保留 KuiperInfer 的历史和作者声明。 [MIT 许可证](LICENSE.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
