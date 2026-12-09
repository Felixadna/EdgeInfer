#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
git -c core.autocrlf=false submodule update --init --depth 1 -- tmp
expected=1e2dafaba60d183d4a5c946a40e3d4570cf01a21
test "$(git -C tmp rev-parse HEAD)" = "$expected"
sha256sum -c <<'EOF'
c5883dfaa8da3feff8c990c783e5f0e8454e64266e62730af9aaed626ffa6489  tmp/resnet/resnet18_batch1.param
73e7b02e463ce277f7e8c716f1b475844c91218d8715e00a7cfc0678ec987f93  tmp/resnet/resnet18_batch1.pnnx.bin
c5883dfaa8da3feff8c990c783e5f0e8454e64266e62730af9aaed626ffa6489  tmp/resnet/demo/resnet18_batch1.pnnx.param
afdadeb462520c59e56ecab8a569366838b4eeec9b513d61bb2329912c3b37be  tmp/resnet/demo/resnet18_batch1.pnnx.bin
EOF
