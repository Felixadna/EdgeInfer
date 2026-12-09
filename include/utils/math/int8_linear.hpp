#ifndef EDGEINFER_UTILS_MATH_INT8_LINEAR_HPP_
#define EDGEINFER_UTILS_MATH_INT8_LINEAR_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace kuiper_infer::utils {

enum class Int8DotKernel { Auto, Scalar };

const char* Int8DotBackendName(Int8DotKernel kernel) noexcept;
// Accumulates integer products. Throws if the length can overflow an INT32 accumulator.
std::int32_t DotInt8(const std::int8_t* a, const std::int8_t* b, std::size_t size,
                    Int8DotKernel kernel);

class Int8LinearWeights {
 public:
  // Weights are K by N in column-major order, with one symmetric scale per output feature.
  static std::optional<Int8LinearWeights> Pack(const float* weights, std::size_t depth,
                                                std::size_t columns);

  // Input and output use column-major layout. False requests the FP32 fallback.
  bool Multiply(const float* input, std::size_t rows, float* output, Int8DotKernel kernel) const;
  std::size_t storage_bytes() const noexcept;

 private:
  std::size_t depth_ = 0;
  std::vector<float> scales_;
  std::vector<std::int8_t> values_;
};

}  // namespace kuiper_infer::utils

#endif
