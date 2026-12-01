#!/bin/bash
# Builds our tools in WSL against the pinned llama.cpp build: tools/moe-trace and
# tools/cost-bench. Run from anywhere:
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/build-trace.sh
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
here=$(cd "$(dirname "$0")" && pwd)
E=/root/moe-engine/engine
cmake -S "$here/moe-trace" -B /root/moe-engine/build-tools -G Ninja \
  -DENGINE=$E -DENGINE_BUILD=$E/build-cuda > /dev/null
cmake --build /root/moe-engine/build-tools
cmake -S "$here/cost-bench" -B /root/moe-engine/build-bench -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DENGINE=$E -DENGINE_BUILD=$E/build-cuda > /dev/null
cmake --build /root/moe-engine/build-bench
ls /root/moe-engine/build-tools/moe-trace /root/moe-engine/build-bench/expert-bench /root/moe-engine/build-bench/pcie-bench
