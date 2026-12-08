#include <array>

#include <armadillo>
#include <gtest/gtest.h>

#include "../../source/layer/details/convolution.hpp"
#include "utils/math/gemm.hpp"

TEST(test_gemm, all_kernels_match_blas_with_block_and_vector_tails) {
  using namespace kuiper_infer::utils;
  constexpr arma::uword rows = 133, cols = 19, depth = 71;
  arma::fmat left(rows, depth), right(depth, cols), actual(rows, cols);
  for (arma::uword i = 0; i < left.n_elem; ++i) {
    left[i] = static_cast<float>(int(i % 37) - 18) / 18.0F;
  }
  for (arma::uword i = 0; i < right.n_elem; ++i) {
    right[i] = static_cast<float>(int(i % 29) - 14) / 14.0F;
  }
  const arma::fmat expected = left * right;
  constexpr std::array kernels{GemmKernel::Reference, GemmKernel::Contiguous,
                               GemmKernel::Blocked, GemmKernel::Avx2, GemmKernel::Neon};
  for (const auto kernel : kernels) {
    SCOPED_TRACE(static_cast<int>(kernel));
    actual.fill(99.0F);
    Gemm(left.memptr(), right.memptr(), actual.memptr(), rows, cols, depth, kernel);
    EXPECT_LE(arma::abs(actual - expected).max(), 2e-5F);
  }
}

TEST(test_gemm, group_one_by_one_uses_disjoint_input_channels_and_biases) {
  using namespace kuiper_infer;
  ConvolutionLayer layer(4, 2, 1, 1, 0, 0, 1, 1, 2, true);
  layer.set_weights(std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
  layer.set_bias(std::vector<float>{-1.0F, 2.0F, -3.0F, 4.0F});
  auto input = std::make_shared<ftensor>(2, 3, 5);
  input->slice(0).fill(2.0F);
  input->slice(1).fill(-3.0F);
  std::vector<sftensor> outputs(1);
  ASSERT_EQ(layer.Forward({input}, outputs), StatusCode::kSuccess);
  ASSERT_TRUE(outputs.front());
  const std::array expected{1.0F, 6.0F, -12.0F, -8.0F};
  for (std::size_t channel = 0; channel < expected.size(); ++channel) {
    EXPECT_EQ(arma::abs(outputs.front()->slice(channel) - expected[channel]).max(), 0.0F);
  }
}
