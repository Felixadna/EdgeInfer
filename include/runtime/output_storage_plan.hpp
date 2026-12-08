#ifndef EDGEINFER_RUNTIME_OUTPUT_STORAGE_PLAN_HPP_
#define EDGEINFER_RUNTIME_OUTPUT_STORAGE_PLAN_HPP_

#include <cstddef>

namespace kuiper_infer {

enum class OutputStorageMode { Reuse, Independent };

// FP32 output payload accounted for at Build time. External inputs, weights,
// container metadata and allocations performed inside layers are excluded.
struct OutputStorageStats {
  std::size_t planned_outputs = 0;
  std::size_t storage_slots = 0;
  std::size_t reused_outputs = 0;
  std::size_t logical_output_bytes = 0;
  std::size_t reserved_output_bytes = 0;
  std::size_t peak_live_output_bytes = 0;
};

}  // namespace kuiper_infer

#endif  // EDGEINFER_RUNTIME_OUTPUT_STORAGE_PLAN_HPP_
