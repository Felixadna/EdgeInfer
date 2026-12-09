#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "../../source/layer/details/linear.hpp"
#include "utils/math/int8_linear.hpp"

namespace {

using namespace kuiper_infer;
using utils::Int8DotKernel;

TEST(test_int8_linear, integer_dispatch_matches_exact_products_with_signed_tails) {
  std::array<std::int8_t, 51> left{}, right{};
  std::int32_t expected = 0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    left[i] = static_cast<std::int8_t>(static_cast<int>(i * 13 % 256) - 128);
    right[i] = static_cast<std::int8_t>(127 - static_cast<int>(i * 19 % 256));
    expected += static_cast<std::int32_t>(left[i]) * right[i];
  }
  EXPECT_EQ(utils::DotInt8(left.data(), right.data(), left.size(), Int8DotKernel::Scalar), expected);
  EXPECT_EQ(utils::DotInt8(left.data(), right.data(), left.size(), Int8DotKernel::Auto), expected);
  EXPECT_EQ(utils::DotInt8(nullptr, nullptr, 0, Int8DotKernel::Auto), 0);
  EXPECT_THROW(utils::DotInt8(nullptr, nullptr, 131072, Int8DotKernel::Scalar),
               std::invalid_argument);
}

TEST(test_int8_linear, packed_weights_use_independent_scales_and_handle_zero_rows) {
  const std::array<float, 6> weights{127, -50, 4, 2.54F, 1, 0};
  const std::array<float, 6> input{127, 0, 1, 0, -2, 0};
  const auto packed = utils::Int8LinearWeights::Pack(weights.data(), 3, 2);
  ASSERT_TRUE(packed);
  EXPECT_EQ(packed->storage_bytes(), 6U + 2U * sizeof(float));
  std::array<float, 4> result{};
  ASSERT_TRUE(packed->Multiply(input.data(), 2, result.data(), Int8DotKernel::Auto));
  EXPECT_EQ(result[0], 127 * 127 - 50 - 8);
  EXPECT_FLOAT_EQ(result[2], static_cast<float>(127 * 127 + 50) * 0.02F);
  EXPECT_EQ(result[1], 0);
  EXPECT_EQ(result[3], 0);
  auto nonfinite = input;
  nonfinite[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(packed->Multiply(nonfinite.data(), 2, result.data(), Int8DotKernel::Auto));
}

TEST(test_int8_linear, runtime_layer_applies_bias_and_refreshes_packed_weights) {
  LinearLayer layer(3, 2, true);
  layer.set_weights(std::vector<float>{127, 2, 1, 254, 4, 2});
  layer.set_bias(std::vector<float>{1, -1});
  ASSERT_TRUE(layer.EnableInt8(Int8DotKernel::Auto));

  auto input = std::make_shared<ftensor>(1, 1, 3);
  input->Fill(std::vector<float>{1, 2, 127}, false);
  std::vector<sftensor> outputs(1);
  ASSERT_EQ(layer.Forward({input}, outputs), StatusCode::kSuccess);
  EXPECT_FLOAT_EQ(outputs[0]->index(0), 259);
  EXPECT_FLOAT_EQ(outputs[0]->index(1), 515);
  layer.set_weights(std::vector<float>{0, 0, 0, 0, 0, 0});
  ASSERT_EQ(layer.Forward({input}, outputs), StatusCode::kSuccess);
  EXPECT_FLOAT_EQ(outputs[0]->index(0), 1);
  EXPECT_FLOAT_EQ(outputs[0]->index(1), -1);
}

}  // namespace
