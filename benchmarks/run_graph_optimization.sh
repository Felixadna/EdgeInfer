#!/usr/bin/env bash
set -euo pipefail

src=${1:?source snapshot required}
out=${2:?output directory required}
image=${3:?fixed image required}
cpu=${4:?CPU number required}
jobs=${5:-4}

export LC_ALL=C GLOG_logtostderr=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
unset EDGEINFER_LINEAR_KERNEL EDGEINFER_PROBE_GRAPH_OPT
export EDGEINFER_PROBE_OUTPUT_STORAGE=reuse
mkdir -p "$out"
cd "$src"

cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBUILD_DEMO=OFF \
  -DBLA_VENDOR=OpenBLAS > "$out/configure.log" 2>&1
cmake --build "$out/build" --parallel "$jobs" > "$out/build.log" 2>&1

test_failed=0
for backend in legacy blas; do
  test_rc=0
  EDGEINFER_CONV_KERNEL="$backend" "$out/build/test/test_kuiper" \
    "--gtest_output=xml:$out/$backend.xml" > "$out/$backend.log" 2>&1 || test_rc=$?
  printf '%s\n' "$test_rc" > "$out/$backend.exit"
  if (( test_rc != 0 )); then test_failed=1; fi
done
if (( test_failed != 0 )); then exit "$test_failed"; fi

cmake -S benchmarks/baseline -B "$out/probe" -DUPSTREAM_ROOT="$src" \
  -DCMAKE_BUILD_TYPE=Release -DEDGEINFER_RUNTIME_PROFILE=ON > "$out/probe-configure.log" 2>&1
cmake --build "$out/probe" --parallel "$jobs" > "$out/probe-build.log" 2>&1

param=tmp/resnet/resnet18_batch1.param
weights=tmp/resnet/resnet18_batch1.pnnx.bin
sha256sum "$param" "$weights" "$image" > "$out/model-input.sha256"
uname -m > "$out/architecture.txt"
taskset -pc $$ > "$out/affinity.txt"
c++ --version > "$out/compiler.txt"
export EDGEINFER_CONV_KERNEL=blas

compare() (
  local mode=$1 scope=$2 round=$3 samples=$4
  local prefix="$out/$mode-$scope-$round"
  if [[ $mode == fusion ]]; then export EDGEINFER_PROBE_GRAPH_OPT=conv_relu; fi
  export EDGEINFER_PROBE_GRAPH_STATS="$prefix.stats.json"
  export EDGEINFER_PROBE_LOGITS="$prefix.logits.txt"
  local args=()
  if [[ $round == trace ]]; then args+=("$prefix.trace.jsonl"); fi
  /usr/bin/time -v -o "$prefix.rss.txt" taskset -c "$cpu" "$out/probe/edgeinfer_resnet_probe" \
    "$param" "$weights" "$image" "$scope" 5 "$samples" "${args[@]}" \
    > "$prefix.csv" 2> "$prefix.log"
)

for round in 1 2 3; do
  if [[ $round == 2 ]]; then
    compare fusion forward "$round" 35
    compare disabled forward "$round" 35
  else
    compare disabled forward "$round" 35
    compare fusion forward "$round" 35
  fi
done
compare disabled forward trace 1
compare fusion forward trace 1
