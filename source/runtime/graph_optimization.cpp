#include "runtime/graph_optimization.hpp"

#include <algorithm>
#include <memory>
#include <vector>

namespace kuiper_infer {
namespace {

pnnx::Operator* FindExclusiveRelu(const pnnx::Operator& conv) {
  if (conv.type != "nn.Conv2d" || conv.outputs.size() != 1) {
    return nullptr;
  }
  const auto* intermediate = conv.outputs.front();
  if (!intermediate || intermediate->producer != &conv || intermediate->consumers.size() != 1 ||
      intermediate->type != 1 || intermediate->shape.empty() ||
      std::any_of(intermediate->shape.begin(), intermediate->shape.end(),
                  [](int dim) { return dim <= 0; })) {
    return nullptr;
  }
  auto* relu = intermediate->consumers.front();
  if (!relu || relu->type != "nn.ReLU" || relu->inputs.size() != 1 ||
      relu->inputs.front() != intermediate || relu->outputs.size() != 1 ||
      !relu->params.empty() || !relu->attrs.empty()) {
    return nullptr;
  }
  const auto* output = relu->outputs.front();
  if (!output || output == intermediate || output->producer != relu || output->type != 1 ||
      output->shape != intermediate->shape) {
    return nullptr;
  }
  return relu;
}

}  // namespace

std::unordered_set<const pnnx::Operator*> FuseConvRelu(pnnx::Graph& graph) {
  std::unordered_set<const pnnx::Operator*> fused;
  // Snapshot the producers so erasure never invalidates iteration.
  std::vector<pnnx::Operator*> candidates;
  for (auto* op : graph.ops) {
    if (op && op->type == "nn.Conv2d") {
      candidates.push_back(op);
    }
  }
  for (auto* conv : candidates) {
    auto* relu = FindExclusiveRelu(*conv);
    if (!relu) {
      continue;
    }
    auto node = std::find(graph.ops.begin(), graph.ops.end(), relu);
    auto* intermediate = conv->outputs.front();
    auto operand = std::find(graph.operands.begin(), graph.operands.end(), intermediate);
    if (node == graph.ops.end() || operand == graph.operands.end()) {
      continue;
    }
    fused.insert(conv);
    conv->outputs.front() = relu->outputs.front();
    conv->outputs.front()->producer = conv;
    // Graph owns its vectors. Transfer removed objects to local ownership during erasure.
    const std::unique_ptr<pnnx::Operator> removed_node(relu);
    const std::unique_ptr<pnnx::Operand> removed_operand(intermediate);
    graph.ops.erase(node);
    graph.operands.erase(operand);
  }
  return fused;
}

}  // namespace kuiper_infer
