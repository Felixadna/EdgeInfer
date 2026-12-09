# EdgeInfer v1.0.0 benchmark and validation

The two systems were benchmarked independently. The source snapshot was `726bb26b52466c33a42d3de471e31bfe234d6ffd`. The `v1.0.0` acceptance commit is `a98229c` and contains the same C++ sources and tests.

## ResNet18 Batch 1

| Forward configuration | x86-64 P50 (ms) | ARM64 P50 (ms) |
|---|---:|---:|
| Legacy convolution with independent output storage | 188.04 | 259.90 |
| Legacy convolution with output storage reuse | 181.35 | 259.73 |
| Reuse with packed BLAS | 146.28 | 136.43 |
| Packed BLAS with Conv2d–ReLU rewrite | 142.60 | 136.78 |
| Combined with INT8 Linear | 144.84 | 136.44 |

Ubuntu 22.04 and GCC 11.4.0 Release builds used the same regression weights and fixed synthetic PPM. The x86-64 host used AMD EPYC 9754 and the ARM64 host used an Alibaba Cloud Yitian ECS CPU. Each timing process was pinned to one CPU and used one thread for OpenMP, OpenBLAS and OpenCV. Each configuration used 3 runs of 5 warmups and 35 timed samples. Percentiles pool 105 samples. Forward excludes image preprocessing and output checks. Warm end-to-end includes those steps. Load time is recorded separately. Peak RSS is the maximum resident set for the process, independently measured in each round.

The output plan used 49 independent slots or 17 under reuse. Reserved output storage changed from 22,988,704 to 10,946,464 bytes. The graph rewrite reduced the executed Layer count from 49 to 40 and produced identical 1,000 scores for the fixed input. Packed BLAS accounts for most of the model-level reduction. The ARM NEON convolution path was verified separately and remains opt-in.

The INT8 path covers only the final Linear layer in this experiment. On a fixed, labeled 50-image subset, with the separately pinned demo weights, the FP32 and INT8 models agreed on 49 Top-1 predictions. Their Top-1 correct counts were 33 and 34 respectively, and each produced 45 correct Top-5 predictions. The sample does not establish accuracy preservation for a larger dataset or an end-to-end INT8 speedup.

On both native Linux architectures, each of four convolution settings passed 387 regression tests. The installed C++ client and ASan/UBSan with leak detection also passed on both hosts.

![Cumulative ResNet18 Forward ablation on x86-64 and ARM64](figures/v1.0.0-forward.png)

[Per-sample timing CSV](data/v1.0.0-timings.csv) · [Summary and RSS measurements](data/v1.0.0-summary.json) · [Independent audit](FINAL_INDEPENDENT_AUDIT.md) · [Model acquisition and reproduction](../docs/GITHUB_PUBLISH_GUIDE.md#从-github-克隆后复现)

The CSV reproduces the timed rows with machine paths and run logs excluded. Earlier M7 runs are recorded separately. [Historical benchmark](FINAL_BENCHMARK.md)
