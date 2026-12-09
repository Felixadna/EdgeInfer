# M5 Conv2d 与 ReLU 图改写

固定 ResNet18 的 PNNX 文件含 51 个节点，其中 20 个为 Conv2d、17 个为 ReLU，BatchNorm 已在转换阶段折叠。图审计识别 9 处 Conv2d 的单一输出只供 ReLU 使用。融合由 `RuntimeGraph(param, weights, GraphOptimization::ConvRelu)` 启用。运行默认构造函数时使用原图。

~~~mermaid
flowchart LR
  subgraph Before["改写前"]
    A["Conv2d"] --> B["中间 FP32 Tensor"] --> C["ReLU"] --> D["下游输入"]
  end
  subgraph After["改写后"]
    E["Conv2d 与原地 ReLU"] --> F["同名下游输入"]
  end
~~~

规则要求一个 FP32 卷积输出恰好被一个普通 ReLU 消费，两个 operand 的静态正维度完全相同，ReLU 无额外参数和属性。改写保留后 ReLU 的 operand、名称和所有消费者，将其生产者改为卷积。改写后重新生成 Runtime 拓扑、消费者关系和内存规划。任何同时读取卷积原始输出的残差、多分支或模型输出都会阻止融合。卷积计算、权重及偏置照常执行，原地调用现有 ReLU 数值实现。

在提交 `5d0b226` 上，ARM64 与 x86 Release 的 legacy 和 BLAS 各通过 382 项。两条新增回归验证多消费者和不匹配 Shape 时拒绝改写，以及真实 ResNet18 在两组输入和重复 Forward 下逐元素一致。

| 设备 | 执行 Layer 数 | 输出缓冲区 | 预留输出字节 | 逻辑峰值在用字节 | Forward P50（ms） | 峰值 RSS（KiB） |
|---|---|---|---|---|---|---|
| ARM64 | 49 → 40 | 17 → 16 | 10,946,464 → 7,735,200 | 6,422,528 → 4,014,080 | 136.976 → 136.834 | 399368 → 397760 |
| x86-64 | 49 → 40 | 17 → 16 | 10,946,464 → 7,735,200 | 6,422,528 → 4,014,080 | 142.339 → 141.258 | 404776 → 403260 |

两个设备各使用同机单线程 BLAS。每轮 5 次预热、35 个样本，轮换顺序，共 3 轮。执行轨迹确认移除了 9 次 Layer 调用。固定图像输出的全部 1,000 个分数在两种路径逐值相等。预留输出容量相对已启用内存复用的路径再下降 29.34%。Forward P50 的差异小于同设备轮间波动，结果支持减少中间存储和图调度次数。

[ARM64 回归、逐帧样本和图轨迹](runs/m5-arm64/) · [x86 回归、逐帧样本和图轨迹](runs/m5-x86/) · [图规则源码](../source/runtime/graph_optimization.cpp) · [复现脚本](../benchmarks/run_graph_optimization.sh)
