#!/usr/bin/env bash
set -euo pipefail

base=${1:?build workspace required}
repo=${2:?Git workspace with initialized models required}
out=${3:?existing output directory required}
probe_sources=${4:?directory containing arm64 and baseline benchmark sources required}
image=${5:?fixed PPM required}

if [[ $(uname -m) != aarch64 ]]; then
  echo "Native AArch64 Linux required" >&2
  exit 1
fi
export LC_ALL=C GLOG_logtostderr=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=1 OPENBLAS_NUM_THREADS=1

param="$repo/tmp/resnet/resnet18_batch1.param"
weights="$repo/tmp/resnet/resnet18_batch1.pnnx.bin"
cd "$repo"
sha256sum tmp/resnet/resnet18_batch1.param tmp/resnet/resnet18_batch1.pnnx.bin \
  tmp/resnet/1.csv tmp/resnet/resnet18_batch8.pnnx.param \
  tmp/resnet/resnet18_batch8.pnnx.bin "$image" > "$out/model-input.sha256"
git rev-parse HEAD > "$out/git-head.txt"
git status --short > "$out/git-status.txt"
git submodule status > "$out/submodules.txt"

run_regression() (
  local stage=$1 backend=$2
  local binary="$base/$stage-build/test/test_kuiper"
  local prefix="$out/$stage-$backend"
  if [[ ! -x "$binary" ]]; then return 0; fi
  cd "$base/$stage-src"
  local result=0
  EDGEINFER_CONV_KERNEL="$backend" timeout 1200 "$binary" "--gtest_output=xml:$prefix.xml" \
    > "$prefix.log" 2>&1 || result=$?
  printf '%s\n' "$result" > "$prefix.exit"
  printf '%s / %s regression exit %s\n' "$stage" "$backend" "$result"
)

run_model() {
  local stage=$1 storage=$2 backend=$3 scope=$4 iteration=$5
  local prefix="$out/model-$stage-$storage-$backend-$scope-$iteration"
  local probe="$base/$stage-probe/edgeinfer_resnet_probe"
  EDGEINFER_PROBE_OUTPUT_STORAGE="$storage" EDGEINFER_CONV_KERNEL="$backend" \
    EDGEINFER_PROBE_LOGITS="$prefix.logits.txt" taskset -c 0 /usr/bin/time -v \
    -o "$prefix.rss.txt" "$probe" "$param" "$weights" "$image" "$scope" 5 35 \
    > "$prefix.csv" 2> "$prefix.log"
}

{
  c++ --version
  cmake --version
  git --version
  python3 --version
  if command -v clang; then clang --version; else echo "Clang unavailable"; fi
  dpkg-query -W libopenblas-dev libarmadillo-dev libgomp1 libgtest-dev libbenchmark-dev \
    libgoogle-glog-dev libopencv-dev
  if command -v perf; then perf stat -e task-clock,cycles -- true || true; else echo "perf unavailable"; fi
} > "$out/toolchain.txt" 2>&1

c++ -std=c++17 -O2 -march=armv8.6-a+i8mm+dotprod "$probe_sources/arm64/isa_probe.cpp" \
  -o "$base/isa_probe"
objdump -d "$base/isa_probe" | grep -E 'sdot|smmla' > "$out/isa-disassembly.txt"
"$base/isa_probe" 3 > "$out/isa-execution.txt"

run_regression release legacy
run_regression release blas
run_regression release neon
run_regression upstream-portable legacy

gemm="$base/release-src/source/utils/math/gemm.cpp"
includes="$base/release-src/include"
c++ -std=c++17 -O3 -fno-tree-vectorize -ffp-contract=off -I"$includes" "$gemm" \
  "$probe_sources/arm64/gemm_smoke.cpp" -o "$base/gemm_smoke"
file "$base/gemm_smoke" > "$out/gemm-smoke.txt"
"$base/gemm_smoke" >> "$out/gemm-smoke.txt"

c++ -std=c++17 -O3 -ffp-contract=off -I"$includes" "$gemm" \
  "$probe_sources/arm64/gemm_benchmark.cpp" -o "$base/gemm_benchmark" -lopenblas
taskset -c 0-3 "$base/gemm_benchmark" > "$out/gemm-samples.csv" 2> "$out/gemm.log"

for stage in release upstream-portable; do
  [[ -s "$base/$stage-src/lib/libkuiper.so" ]] || continue
  profile=OFF
  if [[ $stage == release ]]; then profile=ON; fi
  cmake -G Ninja -S "$probe_sources/baseline" -B "$base/$stage-probe" \
    -DUPSTREAM_ROOT="$base/$stage-src" -DCMAKE_BUILD_TYPE=Release \
    -DEDGEINFER_RUNTIME_PROFILE="$profile" > "$out/$stage-probe-configure.log" 2>&1
  cmake --build "$base/$stage-probe" --parallel 2 > "$out/$stage-probe-build.log" 2>&1
done

for iteration in 1 2 3; do
  for scope in forward end_to_end; do
    if [[ -x "$base/upstream-portable-probe/edgeinfer_resnet_probe" ]]; then
      rc=0
      run_model upstream-portable upstream-default legacy "$scope" "$iteration" || rc=$?
      printf '%s\n' "$rc" > "$out/model-upstream-portable-upstream-default-legacy-$scope-$iteration.exit"
    fi
    modes=(legacy blas neon)
    if [[ $iteration == 2 ]]; then modes=(blas neon legacy); fi
    if [[ $iteration == 3 ]]; then modes=(neon legacy blas); fi
    run_model release independent legacy "$scope" "$iteration"
    for mode in "${modes[@]}"; do
      run_model release reuse "$mode" "$scope" "$iteration"
    done
  done
done

if command -v gdb; then
  EDGEINFER_CONV_KERNEL=neon gdb --batch \
    -ex 'set breakpoint pending on' -ex 'break kuiper_infer::utils::Gemm' \
    -ex run -ex 'bt 8' -ex 'info registers x5' \
    --args "$base/release-probe/edgeinfer_resnet_probe" "$param" "$weights" "$image" forward 0 1 \
    > "$out/model-native-dispatch.log" 2>&1 || true
fi

for mode in 0 1; do
  /usr/bin/time -v -o "$out/storage-$mode.rss.txt" taskset -c 0 \
    "$base/release-build/bench/bench_kuiper" \
    "--benchmark_filter=BM_ResNet18_OutputStorage/$mode/real_time$" --benchmark_min_time=0.3 \
    --benchmark_repetitions=3 --benchmark_out_format=json \
    "--benchmark_out=$out/storage-$mode.json" > "$out/storage-$mode.log" 2>&1
done

run_regression debug neon
