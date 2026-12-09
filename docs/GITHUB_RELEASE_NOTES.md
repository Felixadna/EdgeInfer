# EdgeInfer v1.0.0 — Runtime Optimization and Cross-Architecture Validation

The technical acceptance snapshot is `a98229c`.

- Corrected output Shape binding after graph reordering, multi-input graph ordering, and repeated operand binding. Reused FP32 output storage based on last use.
- Added packed, per-group BLAS convolution and optional AVX2/FMA and ARM NEON paths with fallback behavior.
- Added an opt-in Conv2d–ReLU rewrite, which reduced the fixed ResNet18 graph from 49 to 40 Layer invocations with identical final scores for the fixed input.
- Added optional signed INT8 Linear with INT32 accumulation. On the fixed labeled subset, 49 of 50 Top-1 predictions matched FP32.
- Verified native Linux x86-64 and ARM64 builds. Each convolution setting passed 387 tests on both hosts. ASan, UBSan and leak detection passed. A standalone application successfully linked the installed C++ shared library.

The scope is trusted static PNNX vision models on Linux CPU. Start with a Git checkout and run `bash scripts/fetch_models.sh` to retrieve pinned model assets. GitHub’s source archives omit submodule contents. No model, dataset, binary or private evidence archive is attached.

[Validated benchmark and data](../reports/RELEASE_BENCHMARK.md) · [Build and reproduction](../docs/GITHUB_PUBLISH_GUIDE.md) · [License and acknowledgments](../THIRD_PARTY_NOTICES.md)
