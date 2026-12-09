#!/usr/bin/env bash
set -euo pipefail

src=${1:?source snapshot required}
out=${2:?output directory required}
image=${3:?fixed PPM required}
manifest=${4:?Imagenette manifest required}
cpu=${5:?CPU number required}
jobs=${6:-4}

export LC_ALL=C GLOG_logtostderr=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export EDGEINFER_CONV_KERNEL=blas
unset EDGEINFER_LINEAR_KERNEL EDGEINFER_PROBE_GRAPH_OPT
export EDGEINFER_PROBE_OUTPUT_STORAGE=reuse
mkdir -p "$out"
cd "$src"

cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBUILD_DEMO=OFF \
  -DBLA_VENDOR=OpenBLAS > "$out/configure.log" 2>&1
cmake --build "$out/build" --parallel "$jobs" > "$out/build.log" 2>&1
"$out/build/test/test_kuiper" "--gtest_output=xml:$out/gtests.xml" > "$out/gtests.log" 2>&1
file "$out/build/test/test_kuiper" "$src/lib/libkuiper.so" > "$out/elf.txt"
objdump -dC "$src/lib/libkuiper.so" | awk '/sdot[[:space:]]|vpmaddwd[[:space:]]/ {print}' \
  > "$out/int8-instructions.txt"
taskset -pc $$ > "$out/affinity.txt"
uname -m > "$out/architecture.txt"
c++ --version > "$out/compiler.txt"
cp "$manifest" "$out/validation.csv"

cmake -S benchmarks/baseline -B "$out/probe" -DUPSTREAM_ROOT="$src" -DCMAKE_BUILD_TYPE=Release \
  -DEDGEINFER_RUNTIME_PROFILE=ON > "$out/probe-configure.log" 2>&1
cmake --build "$out/probe" --parallel "$jobs" > "$out/probe-build.log" 2>&1

param="$src/tmp/resnet/resnet18_batch1.param"
weights="$src/tmp/resnet/resnet18_batch1.pnnx.bin"
sha256sum "$param" "$weights" "$image" > "$out/model-input.sha256"
taskset -c "$cpu" "$out/build/bench/bench_kuiper" --benchmark_filter='BM_LinearPrecision' \
  --benchmark_repetitions=5 --benchmark_min_time=0.2 --benchmark_out_format=json \
  "--benchmark_out=$out/linear-bench.json" > "$out/linear-bench.log" 2>&1

run_model() {
  local mode=$1 round=$2
  local prefix="$out/$mode-forward-$round"
  EDGEINFER_LINEAR_KERNEL="$mode" EDGEINFER_PROBE_LOGITS="$prefix.logits.txt" \
    taskset -c "$cpu" /usr/bin/time -v -o "$prefix.rss.txt" "$out/probe/edgeinfer_resnet_probe" \
      "$param" "$weights" "$image" forward 5 35 > "$prefix.csv" 2> "$prefix.log"
}

for round in 1 2 3; do
  if [[ $round == 2 ]]; then
    run_model int8 "$round"
    run_model fp32 "$round"
  else
    run_model fp32 "$round"
    run_model int8 "$round"
  fi
done

taskset -c "$cpu" python3 benchmarks/evaluate_int8_linear.py \
  "$out/probe/edgeinfer_resnet_probe" "$param" "$weights" "$manifest" "$out/accuracy/raw" \
  > "$out/accuracy.json"

demo_param="$src/tmp/resnet/demo/resnet18_batch1.pnnx.param"
demo_weights="$src/tmp/resnet/demo/resnet18_batch1.pnnx.bin"
sha256sum "$demo_param" "$demo_weights" > "$out/demo-model.sha256"
taskset -c "$cpu" python3 benchmarks/evaluate_int8_linear.py \
  "$out/probe/edgeinfer_resnet_probe" "$demo_param" "$demo_weights" "$manifest" \
  "$out/accuracy-demo/raw" > "$out/accuracy-demo.json"
