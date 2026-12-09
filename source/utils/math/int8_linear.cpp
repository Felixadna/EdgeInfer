#include "utils/math/int8_linear.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define EDGEINFER_INT8_AVX2 1
#elif defined(__aarch64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#define EDGEINFER_INT8_DOTPROD 1
#endif

namespace kuiper_infer::utils {
namespace {

constexpr auto kMaxSafeDepth = std::numeric_limits<std::int32_t>::max() / (128 * 128);
constexpr float kQuantizedMaximum = 127.0F;

using Kernel = std::int32_t (*)(const std::int8_t*, const std::int8_t*, std::size_t);

std::int32_t ScalarDot(const std::int8_t* a, const std::int8_t* b, std::size_t size) {
  std::int32_t result = 0;
  for (std::size_t i = 0; i < size; ++i) {
    result += static_cast<std::int32_t>(a[i]) * b[i];
  }
  return result;
}

#ifdef EDGEINFER_INT8_AVX2
__attribute__((target("avx2")))
std::int32_t Avx2Dot(const std::int8_t* a, const std::int8_t* b, std::size_t size) {
  auto accum = _mm256_setzero_si256();
  std::size_t i = 0;
  for (; size - i >= 16; i += 16) {
    const auto left = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
    const auto right = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
    accum = _mm256_add_epi32(
        accum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(left), _mm256_cvtepi8_epi16(right)));
  }
  std::int32_t lanes[8];
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), accum);
  std::int32_t sum = ScalarDot(a + i, b + i, size - i);
  for (const auto lane : lanes) {
    sum += lane;
  }
  return sum;
}
#endif

#ifdef EDGEINFER_INT8_DOTPROD
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("arch=armv8.2-a+dotprod")))
#endif
std::int32_t ArmDot(const std::int8_t* a, const std::int8_t* b, std::size_t size) {
  auto accum = vdupq_n_s32(0);
  std::size_t i = 0;
  for (; size - i >= 16; i += 16) {
    accum = vdotq_s32(accum, vld1q_s8(a + i), vld1q_s8(b + i));
  }
  return vaddvq_s32(accum) + ScalarDot(a + i, b + i, size - i);
}
#endif

Kernel SelectKernel(Int8DotKernel kernel) noexcept {
  if (kernel == Int8DotKernel::Auto) {
#ifdef EDGEINFER_INT8_AVX2
    static const bool available = __builtin_cpu_supports("avx2");
    if (available) return Avx2Dot;
#elif defined(EDGEINFER_INT8_DOTPROD)
    static const bool available = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    if (available) return ArmDot;
#endif
  }
  return ScalarDot;
}

// A zero vector quantizes to all zeros with a unit scale. Nonfinite inputs use FP32.
float Quantize(const float* source, std::size_t size, std::size_t stride, std::int8_t* target) {
  float maximum = 0;
  for (std::size_t i = 0; i < size; ++i) {
    const float value = source[i * stride];
    if (!std::isfinite(value)) return 0;
    maximum = std::max(maximum, std::abs(value));
  }
  const float scale = maximum == 0 ? 1.0F
                                   : std::max(maximum / kQuantizedMaximum,
                                              std::numeric_limits<float>::denorm_min());
  for (std::size_t i = 0; i < size; ++i) {
    const auto quantized = std::lround(source[i * stride] / scale);
    target[i] = static_cast<std::int8_t>(std::clamp(quantized, -127L, 127L));
  }
  return scale;
}

}  // namespace

const char* Int8DotBackendName(Int8DotKernel kernel) noexcept {
  const auto execute = SelectKernel(kernel);
#ifdef EDGEINFER_INT8_AVX2
  if (execute == Avx2Dot) return "avx2";
#elif defined(EDGEINFER_INT8_DOTPROD)
  if (execute == ArmDot) return "dotprod";
#endif
  return "scalar";
}

std::int32_t DotInt8(const std::int8_t* a, const std::int8_t* b, std::size_t size,
                    Int8DotKernel kernel) {
  if (size > kMaxSafeDepth) {
    throw std::invalid_argument("INT8 dot product exceeds the safe INT32 depth");
  }
  if (size == 0) return 0;
  return SelectKernel(kernel)(a, b, size);
}

std::optional<Int8LinearWeights> Int8LinearWeights::Pack(const float* weights, std::size_t depth,
                                                       std::size_t columns) {
  if (!weights || depth == 0 || depth > kMaxSafeDepth || columns == 0 ||
      columns > std::numeric_limits<std::size_t>::max() / depth) {
    return std::nullopt;
  }
  Int8LinearWeights result;
  result.depth_ = depth;
  result.scales_.resize(columns);
  result.values_.resize(depth * columns);
  for (std::size_t column = 0; column < columns; ++column) {
    const std::size_t offset = column * depth;
    result.scales_[column] = Quantize(weights + offset, depth, 1, result.values_.data() + offset);
    if (result.scales_[column] == 0) return std::nullopt;
  }
  return result;
}

bool Int8LinearWeights::Multiply(const float* input, std::size_t rows, float* output,
                                 Int8DotKernel kernel) const {
  if (!input || !output || depth_ == 0 || scales_.empty() || rows == 0) return false;
  const auto dot = SelectKernel(kernel);
  std::vector<std::int8_t> activation(depth_);
  for (std::size_t row = 0; row < rows; ++row) {
    const float scale = Quantize(input + row, depth_, rows, activation.data());
    if (scale == 0) return false;
    for (std::size_t column = 0; column < scales_.size(); ++column) {
      const auto integer = dot(activation.data(), values_.data() + column * depth_, depth_);
      output[column * rows + row] =
          static_cast<float>(static_cast<double>(integer) * scale * scales_[column]);
    }
  }
  return true;
}

std::size_t Int8LinearWeights::storage_bytes() const noexcept {
  return values_.size() * sizeof(std::int8_t) + scales_.size() * sizeof(float);
}

}  // namespace kuiper_infer::utils
