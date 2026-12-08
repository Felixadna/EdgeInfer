#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "runtime/runtime_ir.hpp"

TEST(test_forward_profile, detached_trace_preserves_output_and_shapes) {
  using namespace kuiper_infer;
  RuntimeGraph graph("tmp/resnet/resnet18_batch1.param", "tmp/resnet/resnet18_batch1.pnnx.bin");
  graph.Build();

  auto input = std::make_shared<ftensor>(3, 224, 224);
  input->Fill(1.0F);
  graph.set_inputs("pnnx_input_0", {input});
  graph.Forward();

  const auto output = graph.get_outputs("pnnx_output_0");
  ASSERT_EQ(output.size(), 1);
  ASSERT_EQ(output.front()->size(), 1000);
  const auto* scores = output.front()->raw_ptr();
  const std::vector<float> expected(scores, scores + output.front()->size());

  const auto first = graph.ForwardWithProfile();
  const auto second = graph.ForwardWithProfile();
  ASSERT_FALSE(first.layers.empty());
  ASSERT_EQ(first.layers.size(), second.layers.size());
  EXPECT_NE(first.layers.data(), second.layers.data());

  int64_t layer_total = 0;
  for (std::size_t index = 0; index < first.layers.size(); ++index) {
    const auto& layer = first.layers[index];
    EXPECT_EQ(layer.name, second.layers[index].name);
    EXPECT_EQ(layer.type, second.layers[index].type);
    EXPECT_GE(layer.elapsed_ns, 0);
    EXPECT_FALSE(layer.input_shapes.empty());
    EXPECT_FALSE(layer.output_shapes.empty());
    layer_total += layer.elapsed_ns;
  }
  EXPECT_LE(layer_total, first.graph_ns);
  EXPECT_EQ(first.layers.front().input_shapes.front(), (std::vector<int32_t>{1, 3, 224, 224}));

  const auto profiled_output = graph.get_outputs("pnnx_output_0");
  ASSERT_EQ(profiled_output.size(), 1);
  ASSERT_EQ(profiled_output.front()->size(), expected.size());
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), profiled_output.front()->raw_ptr()));
}
