#!/usr/bin/env bash
set -euo pipefail

src=${1:?source snapshot required}
out=${2:?output directory required}
image=${3:?fixed image required}
cpu=${4:?CPU number required}
jobs=${5:-4}

export LC_ALL=C GLOG_logtostderr=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
unset EDGEINFER_CONV_KERNEL EDGEINFER_LINEAR_KERNEL EDGEINFER_PROBE_GRAPH_OPT
mkdir -p "$out"
cd "$src"
uname -m > "$out/architecture.txt"
lscpu > "$out/lscpu.txt"
c++ --version > "$out/compiler.txt"
taskset -pc $$ > "$out/affinity.txt"
cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DDEVELOPMENT=ON -DBUILD_DEMO=OFF \
  -DBLA_VENDOR=OpenBLAS > "$out/configure.log" 2>&1
cmake --build "$out/build" --parallel "$jobs" > "$out/build.log" 2>&1
file "$out/build/test/test_kuiper" "$src/lib/libkuiper.so" > "$out/elf.txt"
cp "$out/build/compile_commands.json" "$out/compile_commands.json"
test_failed=0
for backend in legacy blas avx2 neon; do
  rc=0
  EDGEINFER_CONV_KERNEL="$backend" "$out/build/test/test_kuiper" \
    "--gtest_output=xml:$out/$backend.xml" > "$out/$backend.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/$backend.exit"
  if (( rc != 0 )); then test_failed=1; fi
done
if (( test_failed != 0 )); then exit "$test_failed"; fi

cmake -S benchmarks/baseline -B "$out/probe" -DUPSTREAM_ROOT="$src" -DCMAKE_BUILD_TYPE=Release \
  -DEDGEINFER_RUNTIME_PROFILE=ON > "$out/probe-configure.log" 2>&1
cmake --build "$out/probe" --parallel "$jobs" > "$out/probe-build.log" 2>&1
param="$src/tmp/resnet/resnet18_batch1.param"
weights="$src/tmp/resnet/resnet18_batch1.pnnx.bin"
sha256sum "$param" "$weights" "$image" > "$out/model-input.sha256"

run_case() (
  local mode=$1 scope=$2 round=$3
  local prefix="$out/$mode-$scope-$round"
  export EDGEINFER_PROBE_OUTPUT_STORAGE=reuse EDGEINFER_CONV_KERNEL=legacy
  if [[ $mode == independent ]]; then export EDGEINFER_PROBE_OUTPUT_STORAGE=independent; fi
  if [[ $mode == blas || $mode == fusion || $mode == combined ]]; then
    export EDGEINFER_CONV_KERNEL=blas
  fi
  if [[ $mode == fusion || $mode == combined ]]; then export EDGEINFER_PROBE_GRAPH_OPT=conv_relu; fi
  if [[ $mode == combined ]]; then export EDGEINFER_LINEAR_KERNEL=int8; fi
  export EDGEINFER_PROBE_LOGITS="$prefix.logits.txt" EDGEINFER_PROBE_GRAPH_STATS="$prefix.stats.json"
  taskset -c "$cpu" /usr/bin/time -v -o "$prefix.rss.txt" "$out/probe/edgeinfer_resnet_probe" \
    "$param" "$weights" "$image" "$scope" 5 35 > "$prefix.csv" 2> "$prefix.log"
)

for round in 1 2 3; do
  modes=(independent reuse blas fusion combined)
  if [[ $round == 2 ]]; then modes=(blas fusion combined independent reuse); fi
  if [[ $round == 3 ]]; then modes=(combined fusion blas reuse independent); fi
  for mode in "${modes[@]}"; do run_case "$mode" forward "$round"; done
  for mode in independent combined; do run_case "$mode" end_to_end "$round"; done
done

cmake --install "$out/build" --prefix "$out/install" > "$out/install.log" 2>&1
library=$(find "$out/install" -name 'libkuiper.so' -print -quit)
library_dir=$(dirname "${library:?installed shared library was not found}")
c++ -std=c++17 -O2 -I"$out/install/include/edgeinfer" benchmarks/sdk_example.cpp \
  -L"$library_dir" -Wl,-rpath,"$library_dir" -lkuiper -lglog -larmadillo -o "$out/cpp-example"
"$out/cpp-example" "$param" "$weights" > "$out/cpp-example.log" 2>&1
