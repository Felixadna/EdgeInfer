#include "utils/math/gemm.hpp"

#include <algorithm>
#include <stdexcept>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define EDGEINFER_HAS_TARGET_AVX2 1
#endif

namespace kuiper_infer::utils {
namespace {

void Reference(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
               std::size_t depth) {
  for (std::size_t col = 0; col < cols; ++col) {
    for (std::size_t row = 0; row < rows; ++row) {
      float sum = 0.0F;
      for (std::size_t k = 0; k < depth; ++k) {
        sum += a[k * rows + row] * b[col * depth + k];
      }
      c[col * rows + row] = sum;
    }
  }
}

void Contiguous(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
                std::size_t depth) {
  std::fill_n(c, rows * cols, 0.0F);
  for (std::size_t col = 0; col < cols; ++col) {
    for (std::size_t k = 0; k < depth; ++k) {
      const auto* a_col = a + k * rows;
      auto* c_col = c + col * rows;
      const float scale = b[col * depth + k];
      for (std::size_t row = 0; row < rows; ++row) {
        c_col[row] += a_col[row] * scale;
      }
    }
  }
}

void Blocked(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
             std::size_t depth) {
  constexpr std::size_t kRowBlock = 128;
  constexpr std::size_t kDepthBlock = 64;
  constexpr std::size_t kColBlock = 16;
  std::fill_n(c, rows * cols, 0.0F);
  for (std::size_t cb = 0; cb < cols; cb += kColBlock) {
    for (std::size_t rb = 0; rb < rows; rb += kRowBlock) {
      for (std::size_t kb = 0; kb < depth; kb += kDepthBlock) {
        for (std::size_t col = cb; col < std::min(cols, cb + kColBlock); ++col) {
          auto* c_col = c + col * rows;
          for (std::size_t k = kb; k < std::min(depth, kb + kDepthBlock); ++k) {
            const auto* a_col = a + k * rows;
            const float scale = b[col * depth + k];
            for (std::size_t row = rb; row < std::min(rows, rb + kRowBlock); ++row) {
              c_col[row] += a_col[row] * scale;
            }
          }
        }
      }
    }
  }
}

#ifdef EDGEINFER_HAS_TARGET_AVX2
__attribute__((target("avx2,fma")))
void Avx2(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
          std::size_t depth) {
  constexpr std::size_t kVector = 8;
  constexpr std::size_t kColTile = 4;
  for (std::size_t col = 0; col < cols; col += kColTile) {
    const auto width = std::min(kColTile, cols - col);
    std::size_t row = 0;
    for (; rows - row >= kVector; row += kVector) {
      __m256 sums[kColTile] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps()};
      for (std::size_t k = 0; k < depth; ++k) {
        const __m256 av = _mm256_loadu_ps(a + k * rows + row);
        for (std::size_t j = 0; j < width; ++j) {
          const __m256 bv = _mm256_set1_ps(b[(col + j) * depth + k]);
          sums[j] = _mm256_fmadd_ps(av, bv, sums[j]);
        }
      }
      for (std::size_t j = 0; j < width; ++j) {
        _mm256_storeu_ps(c + (col + j) * rows + row, sums[j]);
      }
    }
    for (std::size_t j = 0; j < width; ++j) {
      for (std::size_t tail = row; tail < rows; ++tail) {
        float sum = 0.0F;
        for (std::size_t k = 0; k < depth; ++k) {
          sum += a[k * rows + tail] * b[(col + j) * depth + k];
        }
        c[(col + j) * rows + tail] = sum;
      }
    }
  }
}
#endif

}  // namespace

bool Avx2FmaAvailable() noexcept {
#ifdef EDGEINFER_HAS_TARGET_AVX2
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

void Gemm(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
          std::size_t depth, GemmKernel kernel) {
  if (rows == 0 || cols == 0) {
    return;
  }
  switch (kernel) {
    case GemmKernel::Reference:
      return Reference(a, b, c, rows, cols, depth);
    case GemmKernel::Contiguous:
      return Contiguous(a, b, c, rows, cols, depth);
    case GemmKernel::Avx2:
#ifdef EDGEINFER_HAS_TARGET_AVX2
      if (Avx2FmaAvailable()) {
        return Avx2(a, b, c, rows, cols, depth);
      }
#endif
      [[fallthrough]];
    case GemmKernel::Blocked:
      return Blocked(a, b, c, rows, cols, depth);
  }
  throw std::invalid_argument("Unknown GEMM kernel");
}

}  // namespace kuiper_infer::utils
