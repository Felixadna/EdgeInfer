# EdgeInfer

A C++17 CPU inference runtime for edge AI, based on KuiperInfer. The public upstream is pinned at `64e9561b505431ce0720c800296e2c60e15bebae`. Its operator implementations, parser, tests, copyright and license remain traceable through Git history. [Chinese guide](README.zh-CN.md) · [Upstream README](README.kuiperinfer.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Runtime changes

- Fixed output-shape binding after topological reordering. Reused owning FP32 buffers using each output's last consumer.
- Added per-layer profiling, packed OpenBLAS convolution, portable GEMM, AVX2/FMA and ARM NEON dispatch.
- Added an opt-in Conv2d–ReLU rewrite for static FP32 outputs with one consumer. ResNet18 executes 40 layers instead of 49 and retains identical scores in the fixed-input comparison.
- Added an opt-in INT8 Linear path with dynamic activation scales, per-output weight scales and INT32 accumulation. ARM DOTPROD and x86 AVX2 use exact signed integer products, with a scalar fallback.

## Measured results

| Experiment | Result |
|---|---|
| ResNet18 output allocation plan | 49 → 17 owning slots, 52.38% fewer reserved output bytes |
| x86-64 final ResNet18 Forward, same host and input | 174.316 → 140.555 ms P50 |
| ARM64 final ResNet18 Forward, same host and input | 255.986 → 132.666 ms P50 |
| ARM64 native GEMM, M=3136, N=64, K=576 | Blocked 17.130 ms, NEON 15.377 ms, single-thread OpenBLAS 5.747 ms |
| Conv2d–ReLU, compared with storage reuse | 49 → 40 executed layers, 10,946,464 → 7,735,200 reserved output bytes |
| INT8 Linear, 50 labeled Imagenette samples with upstream demo weights | 49/50 Top-1 agreement with FP32, 45/50 Top-5 for both paths |

[Final measurements](reports/FINAL_BENCHMARK.md) · [Test and architecture validation](reports/FINAL_TEST_REPORT.md) · [Limits and scope](reports/FINAL_LIMITATIONS.md)

## Build and run on Ubuntu

~~~bash
sudo apt-get install build-essential cmake git python3 time \
  libarmadillo-dev libopenblas-dev liblapack-dev libgoogle-glog-dev \
  libgtest-dev libbenchmark-dev libopencv-dev
git submodule update --init --depth 1 tmp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBLA_VENDOR=OpenBLAS
cmake --build build --parallel 4
OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 build/test/test_kuiper
cmake --install build --prefix "$PWD/install"
~~~

Run the tests from the repository root. Select `-DEDGEINFER_NATIVE_ARCH=OFF` for a portable build. Enable packed BLAS with `EDGEINFER_CONV_KERNEL=blas` and the experimental Linear path with `EDGEINFER_LINEAR_KERNEL=int8`. C++ clients opt into graph rewriting with `GraphOptimization::ConvRelu`. [C++ example](benchmarks/sdk_example.cpp) · [Environment and reproducibility](docs/ENVIRONMENT.md)

~~~bash
libdir=$(dirname "$(find "$PWD/install" -name libkuiper.so -print -quit)")
c++ -std=c++17 -O2 -Iinstall/include/edgeinfer benchmarks/sdk_example.cpp \
  -L"$libdir" -Wl,-rpath,"$libdir" -lkuiper -lglog -larmadillo -o edgeinfer_example
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./edgeinfer_example \
  tmp/resnet/resnet18_batch1.param tmp/resnet/resnet18_batch1.pnnx.bin
~~~

## Explore the code

[Architecture diagrams](docs/ARCHITECTURE.md) · [Contribution map](docs/CONTRIBUTIONS.md) · [Source-code guide](docs/SOURCE_CODE_GUIDE.md) · [Learning and interview materials](docs/LEARNING_ROADMAP.md)

[C++ résumé entry](docs/RESUME_CPP_EN.md) · [AI infrastructure résumé entry](docs/RESUME_AI_INFRA_EN.md) · [Evidence map](docs/RESUME_EVIDENCE_MAP.md)

Local v1.0.0 adds two graph-order and binding regressions and a fresh dual-architecture verification. [Independent audit](reports/FINAL_INDEPENDENT_AUDIT.md) · [Reproduction guide](docs/REPRODUCTION_GUIDE.md)
