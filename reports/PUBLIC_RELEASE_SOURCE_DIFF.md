# v1.0.1 source and history audit

The distribution is derived from the v1.0.0 technical acceptance commit `a98229cd93537253cdf2b06fd66fcc0b0552456c` and the release-documentation commit `899d928`. Those IDs identify the original lineage. The published history has different commit IDs because it was filtered in an independent clone.

A Git tree comparison verified identical object IDs and modes for 170 entries against both originals. The comparison covered `source/`, `include/`, `test/`, `bench/`, `benchmarks/`, the root CMake configuration, MIT license, submodule configuration and both Gitlinks. It includes RuntimeGraph, memory planning, GEMM and packed BLAS, AVX2/FMA and ARM NEON, Conv2d–ReLU, signed INT8 Linear and the full regression fixtures.

The publication history retains eligible upstream and project commits and their original authorship. It excludes legacy model blobs, compiled binaries, demo media with unverified redistribution rights, inherited workflows, workstation-specific instructions and internal career documents. Upstream KuiperInfer remains the source and attribution reference. [Original upstream at the pinned revision](https://github.com/zjhellofss/KuiperInfer/tree/64e9561b505431ce0720c800296e2c60e15bebae) · [MIT license](../LICENSE.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

The README and 1,470 release timing rows reflect the v1.0.0 native acceptance runs. v1.0.1 is a distribution update. [Measurements and chart](RELEASE_BENCHMARK.md)
