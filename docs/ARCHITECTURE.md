# EdgeInfer 基线架构

下面的图对应固定版本的视觉推理路径。调用时以 PNNX 参数与权重文件构造图，建立执行顺序和输出存储，再逐节点派发 Layer，最后从输出节点取得 Tensor。

~~~mermaid
flowchart LR
    accTitle: KuiperInfer Vision Inference Flow
    accDescr: PNNX files become a runtime graph, which binds tensors and executes registered layers before collecting graph outputs.
    model["PNNX param + bin"] --> parser["pnnx::Graph::load"]
    parser --> build["RuntimeGraph::Init / Build"]
    build --> registry["LayerRegisterer + topo sort"]
    registry --> memory["RuntimeOperatorUtils output storage"]
    memory --> forward["RuntimeGraph::Forward"]
    input["set_inputs: shared Tensor"] --> forward
    forward --> layer["Layer::Forward + CPU kernel"]
    layer --> propagate["PropagateLayerOutputs"]
    propagate --> output["get_outputs"]
~~~

| 层 | 类、函数和边界 |
|---|---|
| 解析 | `pnnx::Graph::load` 读取参数与权重，`StoreZipReader::open` 读取权重容器。 [源码](../source/runtime/pnnx/ir.cpp#L805) |
| 构图 | `RuntimeGraph::Init` 转换节点、参数和数据契约，`Build` 创建依赖和 Layer、排序、建立输入引用槽及输出 Tensor。 [源码](../source/runtime/runtime_ir.cpp#L46) |
| 执行 | `set_inputs` 传播输入引用，`Forward` 顺序执行算子和传播输出，`get_outputs` 返回输出节点连接的 Tensor 引用。 [源码](../source/runtime/runtime_ir.cpp#L146) |
| 算子 | 注册器按类型创建 Layer，`Layer<float>::Forward()` 将有序输入和输出交给具体实现。Conv2d 调用 im2col 和 Armadillo 乘法，Linear 用权重矩阵视图做乘加。 [注册器](../source/layer/abstract/layer_factory.cpp#L30) · [Layer](../source/layer/abstract/layer.cpp#L56) · [Conv](../source/layer/details/convolution.cpp#L83) · [Linear](../source/layer/details/linear.cpp#L63) |

## Tensor 生命周期

~~~mermaid
flowchart LR
    accTitle: Runtime Tensor Storage Lifetime
    accDescr: Graph setup creates tensor storage and Forward publishes shared references, which remain live through their consumers.
    owner["Build: owning arma::Cube"] --> producer["Layer writes output"]
    producer --> refs["Propagate shared_ptr"]
    refs --> last_use["Last consumer completes"]
    last_use --> reuse["Planner can reuse candidate storage"]
    refs --> exported["get_outputs returns the graph output reference"]
~~~

`Tensor<T>` 对普通分配使用拥有存储的 `arma::Cube<T>`，对地址构造使用借用视图。行、列、通道采用 Armadillo 的列主序，有效地址按 `channel * rows * cols + col * rows + row` 计算。`raw_shapes()` 保留模型维度语义，Cube 有固定的三维表示。基线的复用视图没有独立拥有底层内存，新增规划应保存明确存储所有者并验证输出引用期限。 [Tensor 实现](../source/data/tensor.cpp#L27) · [输出复用](../source/runtime/runtime_op.cpp#L100)

## 新增基线采集入口

`scripts/run_baseline.py` 用固定 Git 对象构建原始引擎，另行构建 `benchmarks/baseline/resnet_probe.cpp`，从相同库采集 FP32 Forward、包含预处理及输出检查的端到端、模型加载和每进程峰值 RSS。后续 Profiler 挂到执行单节点的位置，内存规划在 Build 阶段工作，Kernel 通过原 Layer 路径调用。三者按里程碑接入。 [环境及运行方法](GITHUB_PUBLISH_GUIDE.md)


## 计算图改写

~~~mermaid
flowchart LR
    accTitle: Conv and ReLU graph rewrite
    accDescr: An exclusive FP32 convolution output can be fused when both shapes coincide. The fused node retains the ReLU output operand.
    parsedGraph["Parsed graph"] --> rule{"Single consumer, static equal FP32 shape?"}
    rule -->|Yes| fuse["Fused Conv2d writes the ReLU output operand"]
    rule -->|No| preserve["Keep original Conv2d and ReLU"]
    fuse --> plan["Rebuild topology and output plan"]
    preserve --> plan
~~~

## 卷积与跨架构 Kernel Dispatch

~~~mermaid
flowchart LR
    accTitle: CPU kernel dispatch on x86 and Arm
    accDescr: Conv2d chooses FP32 GEMM while the optional Linear integer path has its own dispatch and retains an FP32 fallback.
    conv["Conv2d"] --> patches["im2col or 1x1 view"]
    weights["Packed weights per group"] --> gemm["FP32 GEMM dispatch"]
    patches --> gemm
    gemm --> blas["OpenBLAS on both architectures"]
    gemm --> avx["x86 AVX2/FMA"]
    gemm --> neon["ARM NEON"]
    gemm --> portable["Legacy or portable blocked"]
    linear["Linear"] --> quant{"INT8 enabled and eligible?"}
    quant -->|No| float["Existing FP32 path"]
    quant -->|Yes| dot["Signed INT8 dot and INT32 accumulation"]
    dot --> simd["AVX2 or ARM DOTPROD with scalar fallback"]
    simd --> bias["Rescale and add FP32 bias"]
~~~

FP32 向量核与整数点积独立选择。打包 BLAS 使用组内权重，避免对每个输出通道单独调用矩阵乘法。图融合描述的是拓扑变化，融合后的 Conv2d 仍使用同一组 CPU 后端。 [卷积源码](../source/layer/details/convolution.cpp) · [图规则](../source/runtime/graph_optimization.cpp) · [整数核](../source/utils/math/int8_linear.cpp)
