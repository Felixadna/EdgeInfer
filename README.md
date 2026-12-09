# EdgeInfer — Lightweight Inference Engine and Runtime Optimization for Edge AI

[简体中文](README.zh-CN.md)

A C++17 CPU inference runtime for edge AI, based on KuiperInfer. The public upstream is pinned at `64e9561b505431ce0720c800296e2c60e15bebae`. Its operator implementations, parser, tests, copyright and license remain traceable through Git history. [Chinese guide](README.zh-CN.md) · [Upstream README](README.kuiperinfer.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Runtime changes

- Fixed output-shape binding after graph reordering, multi-input topological ordering and repeated operand binding. Reused owning FP32 buffers according to the last consumer.
- Added per-layer profiling, packed OpenBLAS convolution, portable GEMM, AVX2/FMA and ARM NEON dispatch.
- Added an opt-in Conv2d–ReLU rewrite for static FP32 outputs with one consumer. ResNet18 executes 40 layers instead of 49 and retains identical scores in the fixed-input comparison.
- Added an opt-in INT8 Linear path with dynamic activation scales, per-output weight scales and INT32 accumulation. ARM DOTPROD and x86 AVX2 use exact signed integer products, with a scalar fallback.

## Measured results

| Experiment | Result |
|---|---|
| ResNet18 output allocation plan | 49 → 17 owning slots, 52.38% fewer reserved output bytes |
| x86-64 final ResNet18 Forward, same host and input | 188.04 → 144.84 ms P50 |
| ARM64 final ResNet18 Forward, same host and input | 259.90 → 136.44 ms P50 |
| Conv2d–ReLU, compared with storage reuse | 49 → 40 executed layers, 10,946,464 → 7,735,200 reserved output bytes |
| INT8 Linear, 50 labeled Imagenette samples with upstream demo weights | 49/50 Top-1 agreement with FP32, 45/50 Top-5 for both paths |

The table uses the v1.0.0 native Linux reruns on the same host for each architecture, with one thread and 105 samples per configuration. Packed BLAS accounts for most of the model-level speedup. The 52.38% reduction applies to reserved output storage. INT8 agreement describes predictions on the fixed subset. Each of four convolution settings passed 387 tests on both architectures. ASan, UBSan with leak detection, and the installed C++ shared-library sample passed on both. [Benchmark, chart and CSV](reports/RELEASE_BENCHMARK.md)

## Build and run on Ubuntu

~~~bash
sudo apt-get install build-essential cmake git python3 time \
  libarmadillo-dev libopenblas-dev liblapack-dev libgoogle-glog-dev \
  libgtest-dev libbenchmark-dev libopencv-dev
bash scripts/fetch_models.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBLA_VENDOR=OpenBLAS
cmake --build build --parallel 4
OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 build/test/test_kuiper
cmake --install build --prefix "$PWD/install"
~~~

Run the tests from the repository root. Select `-DEDGEINFER_NATIVE_ARCH=OFF` for a portable build. Enable packed BLAS with `EDGEINFER_CONV_KERNEL=blas` and the experimental Linear path with `EDGEINFER_LINEAR_KERNEL=int8`. C++ clients opt into graph rewriting with `GraphOptimization::ConvRelu`. [C++ example](benchmarks/sdk_example.cpp) · [Reproduction from a Git clone](docs/GITHUB_PUBLISH_GUIDE.md)

~~~bash
libdir=$(dirname "$(find "$PWD/install" -name libkuiper.so -print -quit)")
c++ -std=c++17 -O2 -Iinstall/include/edgeinfer benchmarks/sdk_example.cpp \
  -L"$libdir" -Wl,-rpath,"$libdir" -lkuiper -lglog -larmadillo -o edgeinfer_example
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./edgeinfer_example \
  tmp/resnet/resnet18_batch1.param tmp/resnet/resnet18_batch1.pnnx.bin
~~~

## Explore the code

[Architecture diagrams](docs/ARCHITECTURE.md) · [Contribution map](docs/CONTRIBUTIONS.md) · [Source-code guide](docs/SOURCE_CODE_GUIDE.md) · v1.0.1 source comparison

## Scope and attribution

Validated on native Linux x86-64 and ARM64 CPU with trusted static PNNX vision graphs. Mobile devices, NPUs, GPUs and concurrent serving are outside the measured scope. INT8 is implemented for Linear. This v1.0.1 distribution preserves KuiperInfer’s author and license notices and retains a filtered development history. The figures above are the v1.0.0 acceptance measurements. [MIT license](LICENSE.md) · [Third-party notices and data sources](THIRD_PARTY_NOTICES.md) · [Known limitations](reports/FINAL_LIMITATIONS.md)
