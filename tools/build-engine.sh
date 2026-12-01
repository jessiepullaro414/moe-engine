#!/bin/bash
# Builds a llama.cpp tree with CUDA for the RTX 3070 Ti (sm_86) into <tree>/build-cuda.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/build-engine.sh [tree]
# Trees: /root/moe-engine/engine (branches baseline, expert-cache-gpu), /root/moe-engine/engine-bias (moe-cache-bias).
set -uo pipefail
tree=${1:-/root/moe-engine/engine}
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd "$tree" || exit 1
start=$(date +%s)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc > /dev/null || exit 1
cmake --build build-cuda -j 8 2>&1 | grep -E 'error|FAILED' | head -30
rc=${PIPESTATUS[0]}
echo "build $tree exit=$rc after $(( $(date +%s) - start )) s"
exit $rc
