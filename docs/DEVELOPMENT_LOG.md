# EdgeInfer 开发日志

## 2026-12-08

- 从公开 KuiperInfer 完整克隆，设置 `upstream`。检出固定 model_zoo 子模块，核对模型文件和 SHA-256。
- 阅读 Tensor、Runtime、PNNX、Layer、Profiler、Conv2d、Linear、构建和测试。做了三份真实 PNNX 参数文件的静态拓扑复算，选定内存规划和 CPU Kernel 作为候选。
- 新增基线运行脚本、批量 1 图像探针及采集脚本单元测试。上游编译从固定对象复制到每次实验的独立目录。
- 在 Windows 核验可用工具、仓库指针和已有模型文件。Linux x86-64 构建、功能回归、RSS、真实延迟和算子结果等待执行环境。 [进度](PROGRESS.md) · [基线准备报告](../reports/M0_PREPARATION.md)
