#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>

#include "runtime/runtime_ir.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: edgeinfer_example resnet18_batch1.param resnet18_batch1.pnnx.bin\n";
    return EXIT_FAILURE;
  }
  using namespace kuiper_infer;
  RuntimeGraph session(argv[1], argv[2]);
  if (!session.Init()) {
    std::cerr << "Unable to read the model files\n";
    return EXIT_FAILURE;
  }
  session.Build();
  auto input = std::make_shared<ftensor>(3, 224, 224);
  input->Fill(1.0F);
  session.set_inputs("pnnx_input_0", {input});
  session.Forward();
  const auto outputs = session.get_outputs("pnnx_output_0");
  if (outputs.size() != 1 || outputs.front()->size() != 1000) {
    return EXIT_FAILURE;
  }
  const auto* scores = outputs.front()->raw_ptr();
  std::cout << "top1=" << std::max_element(scores, scores + 1000) - scores << '\n';
  return EXIT_SUCCESS;
}
