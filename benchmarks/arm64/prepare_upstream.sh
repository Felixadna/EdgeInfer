#!/usr/bin/env bash
set -euo pipefail

repo=${1:?Git workspace required}
src=${2:?new source directory required}
out=${3:?existing output directory required}

mkdir "$src"
git -C "$repo" archive 64e9561 CMakeLists.txt source include test bench LICENSE.md |
  tar -xf - -C "$src"
mkdir -p "$src/source/utils/math"
ln -s "$repo/tmp" "$src/tmp"
(
  cd "$src"
  # Capture precisely the portability changes used in this comparison.
  git -C "$repo" diff 64e9561 e80f5c6 -- \
    source/layer/details/simd.cpp source/layer/details/softmax.cpp > "$out/upstream-portability.patch"
  git apply "$out/upstream-portability.patch"
  # This x86-only include is unused by the fixed upstream convolution source.
  sed -i '/^#include "utils\/math\/fmath.hpp"$/d' source/layer/details/convolution.cpp
)
