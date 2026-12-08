#include <memory>

#include <benchmark/benchmark.h>

#include "runtime/runtime_ir.hpp"

static void BM_ResNet18_OutputStorage(benchmark::State& state) {
  using namespace kuiper_infer;
  const auto mode = state.range(0) == 0 ? OutputStorageMode::Independent : OutputStorageMode::Reuse;
  RuntimeGraph graph("tmp/resnet/resnet18_batch1.param", "tmp/resnet/resnet18_batch1.pnnx.bin");
  graph.Build(mode);
  auto input = std::make_shared<ftensor>(3, 224, 224);
  input->Fill(1.0F);
  graph.set_inputs("pnnx_input_0", {input});
  for (auto _ : state) {
    graph.Forward();
  }
  const auto& stats = graph.output_storage_stats();
  state.counters["planned_outputs"] = static_cast<double>(stats.planned_outputs);
  state.counters["storage_slots"] = static_cast<double>(stats.storage_slots);
  state.counters["reused_outputs"] = static_cast<double>(stats.reused_outputs);
  state.counters["logical_output_bytes"] = static_cast<double>(stats.logical_output_bytes);
  state.counters["reserved_output_bytes"] = static_cast<double>(stats.reserved_output_bytes);
  state.counters["peak_live_output_bytes"] = static_cast<double>(stats.peak_live_output_bytes);
}

BENCHMARK(BM_ResNet18_OutputStorage)->Arg(0)->Arg(1)->UseRealTime()->Unit(benchmark::kMillisecond);
