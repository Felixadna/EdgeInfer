#!/usr/bin/env bash
set -euo pipefail

repo=${1:?Git workspace with models required}
base=${2:?build workspace required}
out=${3:?output directory required}
jobs=${4:-2}

[[ $(uname -m) == aarch64 ]]
mkdir -p "$out"
for stage in release debug; do
  src="$base/$stage-src"
  mkdir "$src"
  git -C "$repo" archive HEAD CMakeLists.txt source include test bench LICENSE.md |
    tar -xf - -C "$src"
  ln -s "$repo/tmp" "$src/tmp"
done
bash "$repo/benchmarks/arm64/prepare_upstream.sh" "$repo" "$base/upstream-portable-src" "$out"
for stage in release debug upstream-portable; do
  config=Release
  if [[ $stage == debug ]]; then config=Debug; fi
  src="$base/$stage-src"
  build="$base/$stage-build"
  rc=0
  cmake -G Ninja -S "$src" -B "$build" -DCMAKE_BUILD_TYPE="$config" -DDEVELOPMENT=ON \
    -DBUILD_DEMO=OFF -DBLA_VENDOR=OpenBLAS > "$out/$stage-configure.log" 2>&1 &&
    /usr/bin/time -v -o "$out/$stage-build.resource.txt" cmake --build "$build" --parallel "$jobs" \
      > "$out/$stage-build.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/$stage-build.exit"
  if [[ $rc != 0 ]]; then
    printf '%s build failed with status %s\n' "$stage" "$rc" >&2
    if [[ $stage == release || $stage == debug ]]; then exit "$rc"; fi
    continue
  fi
  file "$build/test/test_kuiper" "$src/lib/libkuiper.so" > "$out/$stage-elf.txt"
  ldd "$src/lib/libkuiper.so" > "$out/$stage-ldd.txt"
  cp "$build/compile_commands.json" "$out/$stage-compile-commands.json"
done
