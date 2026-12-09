#!/usr/bin/env bash
set -euo pipefail

src=${1:?isolated source snapshot required}
out=${2:?output directory required}
jobs=${3:-4}

export LC_ALL=C GLOG_logtostderr=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1
unset EDGEINFER_CONV_KERNEL EDGEINFER_LINEAR_KERNEL EDGEINFER_PROBE_GRAPH_OPT EDGEINFER_PROBE_OUTPUT_STORAGE
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
mkdir -p "$out"
cd "$src"
flags='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer'
cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Debug -DDEVELOPMENT=ON -DBUILD_DEMO=OFF \
  -DEDGEINFER_NATIVE_ARCH=OFF -DBLA_VENDOR=OpenBLAS "-DCMAKE_CXX_FLAGS_DEBUG=$flags" \
  > "$out/configure.log" 2>&1
cmake --build "$out/build" --target test_kuiper --parallel "$jobs" > "$out/build.log" 2>&1
file "$out/build/test/test_kuiper" > "$out/elf.txt"
set +e
"$out/build/test/test_kuiper" --gtest_output="xml:$out/asan-ubsan.xml" > "$out/asan-ubsan.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$out/asan-ubsan.exit"
exit "$rc"
