#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "utils/math/gemm.hpp"

int main() {
  using namespace kuiper_infer::utils;
  constexpr std::size_t rows = 133, cols = 19, depth = 71;
  std::vector<float> a(rows * depth), b(depth * cols), reference(rows * cols), actual(rows * cols);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 18.0F;
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 14.0F;
  }
  Gemm(a.data(), b.data(), reference.data(), rows, cols, depth, GemmKernel::Reference);
  std::cout << "NeonAvailable=" << NeonAvailable() << " Avx2FmaAvailable=" << Avx2FmaAvailable()
            << '\n';
  for (const auto kernel : {GemmKernel::Neon, GemmKernel::Avx2}) {
    Gemm(a.data(), b.data(), actual.data(), rows, cols, depth, kernel);
    float max_error = 0.0F;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (!std::isfinite(actual[i])) {
        return 1;
      }
      max_error = std::max(max_error, std::abs(actual[i] - reference[i]));
    }
    std::cout << (kernel == GemmKernel::Neon ? "Neon" : "Avx2") << " max_abs_error=" << max_error
              << '\n';
    if (max_error > 2e-5F) {
      return 1;
    }
  }
#if defined(__aarch64__)
  if (!NeonAvailable()) {
    return 1;
  }
#endif
  return 0;
}
