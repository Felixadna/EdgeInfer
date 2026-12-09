#include <cblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "utils/math/gemm.hpp"

namespace {

using kuiper_infer::utils::Gemm;
using kuiper_infer::utils::GemmKernel;

struct Shape {
  int rows, columns, depth;
};

struct Method {
  std::string_view name;
  GemmKernel kernel;
  bool blas;
};

constexpr std::array<Method, 4> methods{{
    {"reference", GemmKernel::Reference, false},
    {"blocked", GemmKernel::Blocked, false},
    {"neon", GemmKernel::Neon, false},
    {"openblas", GemmKernel::Reference, true},
}};

constexpr std::array<Shape, 4> shapes{{
    {7, 3, 5},
    {133, 19, 71},
    {196, 256, 1152},
    {3136, 64, 576},
}};

void Multiply(const Method& method, Shape s, const float* a, const float* b, float* c) {
  if (method.blas) {
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, s.rows, s.columns, s.depth,
                1.0F, a, s.rows, b, s.depth, 0.0F, c, s.rows);
    return;
  }
  Gemm(a, b, c, s.rows, s.columns, s.depth, method.kernel);
}

struct Errors {
  double max_abs = 0;
  double sum_abs = 0;
  double max_rel = 0;
  double sum_ref_abs = 0;
};

Errors Check(Shape s, const std::vector<float>& actual, const std::vector<float>& ref) {
  Errors result;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double diff = std::abs(static_cast<double>(actual[i]) - ref[i]);
    const double magnitude = std::abs(static_cast<double>(ref[i]));
    // Relative error is unstable near zero. Apply a mixed absolute/relative tolerance.
    if (!std::isfinite(diff) || diff > 5e-5 + 5e-5 * magnitude) {
      throw std::runtime_error("GEMM numerical mismatch for depth " + std::to_string(s.depth));
    }
    result.max_abs = std::max(result.max_abs, diff);
    result.sum_abs += diff;
    result.max_rel = std::max(result.max_rel, diff / std::max(magnitude, 1e-5));
    result.sum_ref_abs += magnitude;
  }
  return result;
}

}  // namespace

int main() {
  if (!kuiper_infer::utils::NeonAvailable()) {
    std::cerr << "Native NEON unavailable\n";
    return EXIT_FAILURE;
  }
  std::mt19937 random(251u);
  std::uniform_real_distribution<float> signed_input(-1.0F, 1.0F);
  std::cout << std::setprecision(12)
            << "rows,cols,depth,backend,threads,round,sample,time_ns,"
               "distribution,max_abs,mean_abs,max_rel,relative_l1\n";
  for (const Shape shape : shapes) {
    std::vector<float> a(shape.rows * shape.depth), b(shape.depth * shape.columns);
    std::vector<float> actual(shape.rows * shape.columns), reference(actual.size());
    for (std::string_view distribution : {"signed", "positive"}) {
      const auto sample_value = [&] {
        const float item = signed_input(random);
        // Keep the positive case at moderate magnitude even for long accumulation.
        return distribution == "signed" ? item : (item + 1.0F) * 0.25F;
      };
      std::generate(a.begin(), a.end(), sample_value);
      std::generate(b.begin(), b.end(), sample_value);
      Multiply(methods.front(), shape, a.data(), b.data(), reference.data());

      for (int round = 0; round < 3; ++round) {
        for (std::size_t offset = 0; offset < methods.size(); ++offset) {
          const Method& method = methods[(offset + round) % methods.size()];
          for (const int threads : {1, 2, 4}) {
            if (!method.blas && threads != 1) continue;
            openblas_set_num_threads(threads);
            Multiply(method, shape, a.data(), b.data(), actual.data());
            const Errors errors = Check(shape, actual, reference);
            // Measure signed inputs and retain correctness-only records for positive inputs.
            const int samples = distribution == "signed" ? 35 : 0;
            const int warmups = samples > 0 ? 3 : 0;
            for (int i = -warmups; i < std::max(samples, 1); ++i) {
              long long ns = 0;
              if (samples > 0) {
                const auto start = std::chrono::steady_clock::now();
                Multiply(method, shape, a.data(), b.data(), actual.data());
                ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - start).count();
              }
              if (i < 0) continue;
              std::cout << shape.rows << ',' << shape.columns << ',' << shape.depth << ','
                        << method.name << ',' << threads << ',' << round + 1 << ',' << i << ',';
              if (samples > 0) std::cout << ns;
              std::cout << ',' << distribution << ',' << errors.max_abs << ','
                        << errors.sum_abs / actual.size() << ',' << errors.max_rel << ','
                        << errors.sum_abs / std::max(errors.sum_ref_abs, 1e-12) << '\n';
            }
          }
        }
      }
    }
  }
}
