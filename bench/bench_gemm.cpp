#include <armadillo>
#include <benchmark/benchmark.h>

#include "utils/math/gemm.hpp"

template <kuiper_infer::utils::GemmKernel Kernel>
static void BM_Gemm(benchmark::State& state) {
  const auto rows = static_cast<arma::uword>(state.range(0));
  const auto cols = static_cast<arma::uword>(state.range(1));
  const auto depth = static_cast<arma::uword>(state.range(2));
  const arma::fmat a(rows, depth, arma::fill::ones);
  const arma::fmat b(depth, cols, arma::fill::ones);
  arma::fmat c(rows, cols);
  for (auto _ : state) {
    kuiper_infer::utils::Gemm(a.memptr(), b.memptr(), c.memptr(), rows, cols, depth, Kernel);
    benchmark::DoNotOptimize(c.memptr());
    benchmark::ClobberMemory();
  }
}

static void BM_GemmOpenBLAS(benchmark::State& state) {
  const auto rows = static_cast<arma::uword>(state.range(0));
  const auto cols = static_cast<arma::uword>(state.range(1));
  const auto depth = static_cast<arma::uword>(state.range(2));
  const arma::fmat a(rows, depth, arma::fill::ones);
  const arma::fmat b(depth, cols, arma::fill::ones);
  arma::fmat c(rows, cols);
  for (auto _ : state) {
    c = a * b;
    benchmark::DoNotOptimize(c.memptr());
    benchmark::ClobberMemory();
  }
}

using kuiper_infer::utils::GemmKernel;
BENCHMARK_TEMPLATE(BM_Gemm, GemmKernel::Reference)->Args({3136, 64, 576})->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Gemm, GemmKernel::Contiguous)->Args({3136, 64, 576})->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Gemm, GemmKernel::Blocked)->Args({3136, 64, 576})->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Gemm, GemmKernel::Avx2)->Args({3136, 64, 576})->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK(BM_GemmOpenBLAS)->Args({3136, 64, 576})->UseRealTime()->Unit(benchmark::kMillisecond);
