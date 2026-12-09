#include "utils/math/gemm.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define EDGEINFER_HAS_TARGET_AVX2 1
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#define EDGEINFER_HAS_NEON 1
#endif

namespace kuiper_infer::utils {
namespace {

// Limit the length of each FP32 accumulation chain before reducing partial sums.
constexpr std::size_t kDepthChunk = 64;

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
  constexpr std::size_t kColBlock = 16;
  std::fill_n(c, rows * cols, 0.0F);
  for (std::size_t cb = 0; cb < cols; cb += kColBlock) {
    for (std::size_t rb = 0; rb < rows; rb += kRowBlock) {
      const std::size_t block_rows = std::min(kRowBlock, rows - rb);
      for (std::size_t kb = 0; kb < depth; kb += kDepthChunk) {
        for (std::size_t col = cb; col < std::min(cols, cb + kColBlock); ++col) {
          std::array<float, kRowBlock> partial{};
          auto* c_col = c + col * rows + rb;
          const std::size_t end = kb + std::min(kDepthChunk, depth - kb);
          for (std::size_t k = kb; k < end; ++k) {
            const auto* a_col = a + k * rows + rb;
            const float scale = b[col * depth + k];
            for (std::size_t row = 0; row < block_rows; ++row) {
              partial[row] += a_col[row] * scale;
            }
          }
          for (std::size_t row = 0; row < block_rows; ++row) {
            c_col[row] += partial[row];
          }
        }
      }
    }
  }
}

[[maybe_unused]] float DotRow(const float* a_row, const float* b_col, std::size_t rows,
                              std::size_t depth) {
  double result = 0.0;
  for (std::size_t k = 0; k < depth; ++k) {
    result += static_cast<double>(a_row[k * rows]) * b_col[k];
  }
  return static_cast<float>(result);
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
      for (std::size_t begin = 0; begin < depth;) {
        const std::size_t end = begin + std::min(kDepthChunk, depth - begin);
        __m256 partial[kColTile] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                                   _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (std::size_t k = begin; k < end; ++k) {
          const __m256 av = _mm256_loadu_ps(a + k * rows + row);
          for (std::size_t j = 0; j < width; ++j) {
            const __m256 bv = _mm256_set1_ps(b[(col + j) * depth + k]);
            partial[j] = _mm256_fmadd_ps(av, bv, partial[j]);
          }
        }
        for (std::size_t j = 0; j < width; ++j) {
          sums[j] = _mm256_add_ps(sums[j], partial[j]);
        }
        begin = end;
      }
      for (std::size_t j = 0; j < width; ++j) {
        _mm256_storeu_ps(c + (col + j) * rows + row, sums[j]);
      }
    }
    for (std::size_t j = 0; j < width; ++j) {
      for (std::size_t tail = row; tail < rows; ++tail) {
        c[(col + j) * rows + tail] = DotRow(a + tail, b + (col + j) * depth, rows, depth);
      }
    }
  }
}
#endif

#ifdef EDGEINFER_HAS_NEON
void Neon(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
          std::size_t depth) {
  constexpr std::size_t kVector = 4;
  constexpr std::size_t kColTile = 4;
  for (std::size_t col = 0; col < cols; col += kColTile) {
    const auto width = std::min(kColTile, cols - col);
    std::size_t row = 0;
    for (; rows - row >= kVector; row += kVector) {
      float32x4_t sums[kColTile] = {vdupq_n_f32(0), vdupq_n_f32(0),
                                   vdupq_n_f32(0), vdupq_n_f32(0)};
      for (std::size_t begin = 0; begin < depth;) {
        const std::size_t end = begin + std::min(kDepthChunk, depth - begin);
        float32x4_t partial[kColTile] = {vdupq_n_f32(0), vdupq_n_f32(0),
                                        vdupq_n_f32(0), vdupq_n_f32(0)};
        for (std::size_t k = begin; k < end; ++k) {
          const auto av = vld1q_f32(a + k * rows + row);
          for (std::size_t j = 0; j < width; ++j) {
            partial[j] = vfmaq_n_f32(partial[j], av, b[(col + j) * depth + k]);
          }
        }
        for (std::size_t j = 0; j < width; ++j) {
          sums[j] = vaddq_f32(sums[j], partial[j]);
        }
        begin = end;
      }
      for (std::size_t j = 0; j < width; ++j) {
        vst1q_f32(c + (col + j) * rows + row, sums[j]);
      }
    }
    for (std::size_t j = 0; j < width; ++j) {
      for (std::size_t tail = row; tail < rows; ++tail) {
        c[(col + j) * rows + tail] = DotRow(a + tail, b + (col + j) * depth, rows, depth);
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

bool NeonAvailable() noexcept {
#if defined(EDGEINFER_HAS_NEON) && defined(__linux__)
  static const bool available = (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
  return available;
#elif defined(EDGEINFER_HAS_NEON)
  return true;
#else
  return false;
#endif
}

void Gemm(const float* a, const float* b, float* c, std::size_t rows, std::size_t cols,
          std::size_t depth, GemmKernel kernel) {
  if (rows == 0 || cols == 0) {
    return;
  }
  if (depth == 0) {
    std::fill_n(c, rows * cols, 0.0F);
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
      return Blocked(a, b, c, rows, cols, depth);
    case GemmKernel::Neon:
#ifdef EDGEINFER_HAS_NEON
      if (NeonAvailable()) {
        return Neon(a, b, c, rows, cols, depth);
      }
#endif
      return Blocked(a, b, c, rows, cols, depth);
    case GemmKernel::Blocked:
      return Blocked(a, b, c, rows, cols, depth);
  }
  throw std::invalid_argument("Unknown GEMM kernel");
}

}  // namespace kuiper_infer::utils
