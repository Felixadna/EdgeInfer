#include <armadillo>
#include <benchmark/benchmark.h>

#include "utils/math/int8_linear.hpp"

namespace {
using namespace kuiper_infer::utils;

void BM_LinearPrecision(benchmark::State& state) {
  const auto mode = state.range(0);
  const arma::uword rows = state.range(1);
  constexpr arma::uword depth = 512, outputs = 1000;
  const arma::fmat input(rows, depth, arma::fill::randn);
  const arma::fmat weights(depth, outputs, arma::fill::randn);
  arma::fmat result(rows, outputs);
  const auto packed = Int8LinearWeights::Pack(weights.memptr(), depth, outputs);
  if (!packed) {
    state.SkipWithError("Invalid benchmark weights");
    return;
  }
  const auto kernel = mode == 1 ? Int8DotKernel::Scalar : Int8DotKernel::Auto;
  for (auto _ : state) {
    if (mode == 0) {
      result = input * weights;
    } else {
      packed->Multiply(input.memptr(), rows, result.memptr(), kernel);
    }
    benchmark::DoNotOptimize(result.memptr());
    benchmark::ClobberMemory();
  }
  state.SetLabel(mode == 0 ? "fp32" : Int8DotBackendName(kernel));
  state.counters["weight_payload_bytes"] =
      static_cast<double>(mode == 0 ? weights.n_elem * sizeof(float) : packed->storage_bytes());
}

BENCHMARK(BM_LinearPrecision)
    ->Args({0, 1})->Args({1, 1})->Args({2, 1})
    ->Args({0, 8})->Args({1, 8})->Args({2, 8})
    ->UseRealTime()->Unit(benchmark::kMicrosecond);

}  // namespace
