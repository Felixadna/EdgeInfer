#ifndef EDGEINFER_RUNTIME_GRAPH_OPTIMIZATION_HPP_
#define EDGEINFER_RUNTIME_GRAPH_OPTIMIZATION_HPP_

#include <unordered_set>

#include "runtime/pnnx/ir.h"

namespace kuiper_infer {

enum class GraphOptimization { Disabled, ConvRelu };

// Returned producers must apply ReLU to their output before it is published.
std::unordered_set<const pnnx::Operator*> FuseConvRelu(pnnx::Graph& graph);

}  // namespace kuiper_infer

#endif
