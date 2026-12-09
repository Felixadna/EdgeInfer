#include <algorithm>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "runtime/runtime_ir.hpp"

namespace {
using namespace kuiper_infer;
constexpr char kNoWeights[] = "test/fixtures/no_weights.bin";

TEST(test_output_storage, merge_waits_for_both_input_paths) {
  for (auto mode : {OutputStorageMode::Independent, OutputStorageMode::Reuse}) {
    RuntimeGraph graph("test/fixtures/multi_input_merge.param", kNoWeights);
    graph.Build(mode);
    auto left = std::make_shared<ftensor>(1, 2, 2);
    auto right = std::make_shared<ftensor>(1, 2, 2);
    left->Fill(2.0F);
    right->Fill(3.0F);
    graph.set_inputs("pnnx_input_0", {left});
    graph.set_inputs("pnnx_input_1", {right});
    const auto profile = graph.ForwardWithProfile();
    ASSERT_EQ(profile.layers.size(), 4U);
    EXPECT_EQ(profile.layers.back().name, "sum");
    const auto outputs = graph.get_outputs("pnnx_output_0");
    ASSERT_EQ(outputs.size(), 1U);
    for (uint32_t i = 0; i < outputs.front()->size(); ++i) {
      EXPECT_EQ(outputs.front()->index(i), 5.0F);
    }
  }
}

TEST(test_output_storage, shares_one_binding_across_repeated_input_positions) {
  RuntimeGraph graph("test/fixtures/repeated_input.param", kNoWeights);
  graph.Build();
  auto input = std::make_shared<ftensor>(1, 2, 2);
  for (uint32_t i = 0; i < input->size(); ++i) {
    input->index(i) = static_cast<float>(i) - 2.0F;
  }
  graph.set_inputs("pnnx_input_0", {input});
  graph.Forward();
  const auto outputs = graph.get_outputs("pnnx_output_0");
  ASSERT_EQ(outputs.size(), 1U);
  for (uint32_t i = 0; i < input->size(); ++i) {
    EXPECT_EQ(outputs.front()->index(i), 2.0F * input->index(i));
  }
}

TEST(test_output_storage, reordered_branches_use_their_own_shapes) {
  RuntimeGraph graph("test/fixtures/branched_relu_pool.param", kNoWeights);
  graph.Build();
  auto input = std::make_shared<ftensor>(1, 4, 4);
  for (uint32_t row = 0; row < 4; ++row) {
    for (uint32_t col = 0; col < 4; ++col) {
      input->at(0, row, col) = static_cast<float>(row * 4 + col) - 8.0F;
    }
  }
  graph.set_inputs("pnnx_input_0", {input});
  graph.Forward();

  const auto outputs = graph.get_outputs("pnnx_output_0");
  ASSERT_EQ(outputs.size(), 2U);
  EXPECT_EQ(outputs[0]->shapes(), (std::vector<uint32_t>{1, 2, 2}));
  EXPECT_EQ(outputs[1]->shapes(), (std::vector<uint32_t>{1, 4, 4}));
  EXPECT_EQ(outputs[0]->at(0, 0, 0), -3.0F);
  EXPECT_EQ(outputs[0]->at(0, 0, 1), -1.0F);
  EXPECT_EQ(outputs[0]->at(0, 1, 0), 5.0F);
  EXPECT_EQ(outputs[0]->at(0, 1, 1), 7.0F);
  for (uint32_t row = 0; row < 4; ++row) {
    for (uint32_t col = 0; col < 4; ++col) {
      EXPECT_EQ(outputs[1]->at(0, row, col), std::max(0.0F, input->at(0, row, col)));
    }
  }
}

TEST(test_output_storage, only_reuses_expired_slots_and_outputs_remain_owned) {
  sftensor saved;
  {
    RuntimeGraph graph("test/fixtures/relu_chain.param", kNoWeights);
    graph.Build();
    const auto& stats = graph.output_storage_stats();
    EXPECT_EQ(stats.planned_outputs, 4U);
    EXPECT_EQ(stats.storage_slots, 2U);
    EXPECT_EQ(stats.reused_outputs, 2U);
    EXPECT_EQ(stats.logical_output_bytes, 64U);
    EXPECT_EQ(stats.reserved_output_bytes, 32U);
    EXPECT_EQ(stats.peak_live_output_bytes, 32U);

    for (const float value : {2.0F, -1.0F, 4.0F}) {
      auto input = std::make_shared<ftensor>(1, 2, 2);
      input->Fill(value);
      graph.set_inputs("pnnx_input_0", {input});
      graph.Forward();
      saved = graph.get_outputs("pnnx_output_0").at(0);
      EXPECT_EQ(saved->index(0), std::max(0.0F, value));
    }
  }
  ASSERT_TRUE(saved);
  EXPECT_EQ(saved->index(3), 4.0F);
}

TEST(test_output_storage, resnet_reuse_matches_independent_buffers) {
  RuntimeGraph reuse("tmp/resnet/resnet18_batch1.param", "tmp/resnet/resnet18_batch1.pnnx.bin");
  RuntimeGraph independent(reuse.param_path(), reuse.bin_path());
  reuse.Build();
  independent.Build(OutputStorageMode::Independent);
  const auto& pooled = reuse.output_storage_stats();
  const auto& separate = independent.output_storage_stats();
  EXPECT_GT(pooled.reused_outputs, 0U);
  EXPECT_LT(pooled.reserved_output_bytes, separate.reserved_output_bytes);
  EXPECT_EQ(pooled.peak_live_output_bytes, separate.peak_live_output_bytes);
  EXPECT_EQ(separate.logical_output_bytes, separate.reserved_output_bytes);
  EXPECT_EQ(separate.planned_outputs, separate.storage_slots);
  EXPECT_EQ(separate.reused_outputs, 0U);

  auto input = std::make_shared<ftensor>(3, 224, 224);
  for (const float value : {1.0F, 0.5F}) {
    input->Fill(value);
    reuse.set_inputs("pnnx_input_0", {input});
    independent.set_inputs("pnnx_input_0", {input});
    reuse.Forward();
    independent.Forward();
    const auto actual = reuse.get_outputs("pnnx_output_0").at(0);
    const auto expected = independent.get_outputs("pnnx_output_0").at(0);
    ASSERT_EQ(actual->size(), 1000U);
    ASSERT_EQ(actual->size(), expected->size());
    EXPECT_TRUE(std::equal(actual->raw_ptr(), actual->raw_ptr() + actual->size(), expected->raw_ptr()));
  }
}
}  // namespace
