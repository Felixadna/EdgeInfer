#include <gtest/gtest.h>

#include "runtime/runtime_ir.hpp"

namespace {

using namespace kuiper_infer;

TEST(test_graph_optimization, only_fuses_exclusive_fp32_outputs_with_equal_shape) {
  pnnx::Graph graph;
  auto* conv = graph.new_operator("nn.Conv2d", "conv");
  auto* relu = graph.new_operator("nn.ReLU", "relu");
  auto* residual = graph.new_operator("pnnx.Expression", "residual");
  auto* intermediate = graph.new_operand("pre_relu");
  auto* output = graph.new_operand("post_relu");
  intermediate->type = output->type = 1;
  intermediate->shape = output->shape = {1, 2, 4, 4};
  intermediate->producer = conv;
  output->producer = relu;
  conv->outputs = {intermediate};
  relu->inputs = {intermediate};
  relu->outputs = {output};
  intermediate->consumers = {relu, residual};
  output->consumers = {residual};
  residual->inputs = {intermediate, output};

  EXPECT_TRUE(FuseConvRelu(graph).empty());
  ASSERT_EQ(graph.ops.size(), 3U);
  EXPECT_EQ(residual->inputs.front(), intermediate);

  // A residual can consume the post-ReLU value. It may not also consume the pre-ReLU value.
  residual->inputs = {output};
  intermediate->consumers = {relu};
  output->shape = {1, 3, 4, 4};
  EXPECT_TRUE(FuseConvRelu(graph).empty());
  output->shape = intermediate->shape;
  EXPECT_EQ(FuseConvRelu(graph).count(conv), 1U);
  ASSERT_EQ(graph.ops.size(), 2U);
  ASSERT_EQ(graph.operands.size(), 1U);
  EXPECT_EQ(conv->outputs.front(), output);
  EXPECT_EQ(output->producer, conv);
  EXPECT_EQ(residual->inputs.front(), output);
}

TEST(test_graph_optimization, resnet18_fusion_replans_storage_and_preserves_forward) {
  const char* param = "tmp/resnet/resnet18_batch1.param";
  const char* weights = "tmp/resnet/resnet18_batch1.pnnx.bin";
  RuntimeGraph original(param, weights);
  RuntimeGraph optimized(param, weights, GraphOptimization::ConvRelu);
  original.Build();
  optimized.Build();
  EXPECT_EQ(original.output_storage_stats().planned_outputs, 49U);
  EXPECT_EQ(optimized.output_storage_stats().planned_outputs, 40U);
  auto input = std::make_shared<ftensor>(3, 224, 224);
  for (float offset : {-0.5F, 0.2F}) {
    for (uint32_t index = 0; index < input->size(); ++index) {
      input->index(index) = static_cast<float>(index % 47) * 0.025F + offset;
    }
    original.set_inputs("pnnx_input_0", {input});
    optimized.set_inputs("pnnx_input_0", {input});
    original.Forward();
    optimized.Forward();
    const auto expected = original.get_outputs("pnnx_output_0");
    const auto actual = optimized.get_outputs("pnnx_output_0");
    ASSERT_EQ(expected.size(), 1U);
    ASSERT_EQ(actual.size(), 1U);
    ASSERT_EQ(expected.front()->size(), actual.front()->size());
    for (uint32_t index = 0; index < actual.front()->size(); ++index) {
      EXPECT_FLOAT_EQ(expected.front()->index(index), actual.front()->index(index));
    }
  }
}

}  // namespace
