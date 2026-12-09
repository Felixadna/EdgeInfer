# 最终适用范围与已知限制

- EdgeInfer 的架构验收覆盖 Linux CPU 上的固定公开视觉模型。Android、手机端实机、Jetson、NPU、GPU 和云端并发服务本次未做性能或部署验收。
- Runtime 存储规划面向静态 FP32 Shape。同一 `RuntimeGraph` 的执行修改共享 Tensor 和状态，调用方应串行复用一个实例。下一轮 Forward 可以覆盖前一轮共享输出内容，跨迭代持久保存应复制 Tensor 数据。并发调用与数据竞争未做系统性 TSan 验证。
- 图改写只覆盖静态 FP32、同 Shape、单消费者 Conv2d–ReLU。固定图已经有折叠的 Conv-BN。动态 Shape、额外 Pass 与图级硬件后端在本次计划之外。
- INT8 只替换 Linear 包含点积部分，卷积及其余图仍为 FP32。内部保留 FP32 权重供回退。尚无整图 INT8、校准式 Conv2d PTQ、QAT 或通用量化模型导入。
- 50 张 Imagenette 的 Top-1 变化只有一张图，精度样本仅适合复查数据流与异常。回归权重有预测坍缩，带标签结果使用独立的演示权重。结果不能用于估算更大数据集上的精度。
- ResNet18 的整图收益验证在固定输入、单线程和两台云实例上。压缩权重副本、输出预留空间、活跃逻辑内存和 RSS 分别统计。NEON 自研 Kernel 及 INT8 单层收益需要单独解读。
- 安装交付为 C++ 共享库和调用示例，接口沿用上游 C++ 类型和依赖。模型解析的部分失败路径会经 `CHECK` 终止进程。缺少稳定 C ABI、对不受信任模型的鲁棒性验证及 Windows 原生运行测试。
- 工程审计以源码走查、双架构 C++ 回归、独立安装运行及可取得的 sanitizer 日志为准。Sanitizer 覆盖范围与剩余项见最终测试报告。 [测试报告](FINAL_TEST_REPORT.md)
