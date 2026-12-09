# EdgeInfer GitHub 发布与复现

## 从 GitHub 克隆后复现

GitHub 远程可用后，先检出经审计的目标分支。需要从其他已授权的 Git 源克隆时，将下面的地址替换为该 Git 源。在 Ubuntu 22.04 的原生 x86-64 或 ARM64 环境中执行。

~~~bash
git clone https://github.com/Felixadna/EdgeInfer.git
cd EdgeInfer
sudo apt-get install build-essential cmake git python3 time \
  libarmadillo-dev libopenblas-dev liblapack-dev libgoogle-glog-dev \
  libgtest-dev libbenchmark-dev libopencv-dev
bash scripts/fetch_models.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON \
  -DBUILD_DEMO=OFF -DBLA_VENDOR=OpenBLAS
cmake --build build --parallel 4
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 \
  build/test/test_kuiper --gtest_filter='test_output_storage.*:test_graph_optimization.*:test_int8_linear.*'
~~~

模型父仓中的 Gitlink 固定了公开上游的模型版本。获取脚本核对整个子模块提交与主要定时及精度模型的四个 SHA-256。GitHub 自动生成的 Source code ZIP/TAR 不含子模块，应使用 Git 克隆。模型和数据许可详见 [第三方声明](../THIRD_PARTY_NOTICES.md)。

从源码根目录调用已存在的固定 PPM 生成器，生成与实验相同的 224×224 合成输入，再启动完整复测。将结果写到源码目录之外的独立目录。

~~~bash
root="$PWD"
lab=$(mktemp -d)
python3 -c 'import sys; from pathlib import Path; from scripts.run_baseline import write_input; write_input(Path(sys.argv[1]))' "$lab/input.ppm"
cpu=$(awk '/Cpus_allowed_list:/{split($2,a,/[-,]/); print a[1]}' /proc/self/status)
bash benchmarks/run_final_validation.sh "$root" "$lab/release" "$lab/input.ppm" "$cpu" 4
~~~

[脱敏计时数据、图表与验证口径](../reports/RELEASE_BENCHMARK.md)

## 版本与数据

v1.0.1 为 GitHub 分发版，技术验收版本为本地 v1.0.0（a98229c）。两者的推理源码与测试一致。

v1.0.1 源码比对 · [性能证据](../reports/RELEASE_BENCHMARK.md)
