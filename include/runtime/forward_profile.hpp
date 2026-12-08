#ifndef EDGEINFER_RUNTIME_FORWARD_PROFILE_HPP_
#define EDGEINFER_RUNTIME_FORWARD_PROFILE_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace kuiper_infer {

struct LayerProfile {
  std::string name;
  std::string type;
  std::vector<std::vector<int32_t>> input_shapes;
  std::vector<std::vector<int32_t>> output_shapes;
  int64_t elapsed_ns = 0;
};

struct ForwardProfile {
  // Includes graph bookkeeping and trace collection. Layer timings cover Forward only.
  int64_t graph_ns = 0;
  std::vector<LayerProfile> layers;
};

}  // namespace kuiper_infer

#endif  // EDGEINFER_RUNTIME_FORWARD_PROFILE_HPP_
