#!/bin/bash
# Portable CUDA build of a llama.cpp tree for another machine: every CPU variant as its own backend
# library, the best one picked at run time (like Ollama ships). A -march=native build from the dev
# laptop (Alder Lake) dies with "Illegal instruction" on the target laptop's Tiger Lake CPU.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/build-dist.sh [tree]
set -uo pipefail
tree=${1:-/root/moe-engine/engine-bias}
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd "$tree" || exit 1
start=$(date +%s)
cmake -S . -B build-dist -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DLLAMA_BUILD_TESTS=OFF > /dev/null || exit 1
cmake --build build-dist -j 8 --target llama-server 2>&1 | grep -E 'error|FAILED' | head -20
cmake --build build-dist -j 8 2>&1 | grep -E 'error|FAILED' | head -20
rc=${PIPESTATUS[0]}
echo "build-dist exit=$rc after $(( $(date +%s) - start )) s"
ls build-dist/bin | grep -e '^llama-server$' -e 'libggml-cpu' -e 'libggml-cuda' | tr '\n' ' '
