#ifndef EDGEINFER_UTILS_MATH_GEMM_HPP_
#define EDGEINFER_UTILS_MATH_GEMM_HPP_

#include <cstddef>

namespace kuiper_infer::utils {

enum class GemmKernel { Reference, Contiguous, Blocked, Avx2, Neon };

[[nodiscard]] bool Avx2FmaAvailable() noexcept;
[[nodiscard]] bool NeonAvailable() noexcept;

// Overwrites C with A * B in column-major storage. A, B and C may not overlap.
// A is rows by depth, B is depth by cols, and C is rows by cols.
// A SIMD choice uses the blocked implementation when its ISA is unavailable.
void Gemm(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
          std::size_t depth, GemmKernel kernel);

}  // namespace kuiper_infer::utils

#endif  // EDGEINFER_UTILS_MATH_GEMM_HPP_
