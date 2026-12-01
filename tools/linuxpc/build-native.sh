#!/bin/bash
# Builds llama.cpp on the target laptop itself, for its own CPU (Tiger Lake, AVX-512) and GPU
# (RTX A2000, sm_86), with our three patches (expert biases on the device, looped layers sharing
# cache slots, a fresh GPU copy of a reused offloaded weight in each split). Toolchain from the distro: nvidia-cuda-toolkit (12.4, host compiler g++-13),
# cmake, ninja-build, ccache.
#   bash build-native.sh            -> ~/src/llama.cpp/build/bin/llama-server
set -euo pipefail
TAG=b12865
mkdir -p ~/src && cd ~/src
[ -d moe-engine ] || git clone -q https://github.com/jessiepullaro414/moe-engine.git
git -C moe-engine pull -q --ff-only
if [ ! -d llama.cpp ]; then
  git clone -q --depth 1 --branch $TAG https://github.com/ggml-org/llama.cpp.git
  cd llama.cpp
  git -c user.name=build -c user.email=build@localhost am -q \
    ../moe-engine/patches/0001-moe-cache-keep-the-expert-biases-of-cached-layers-on.patch \
    ../moe-engine/patches/0001-moe-cache-share-the-slots-of-looped-layers-that-run-.patch \
    ../moe-engine/patches/0001-ggml-backend-give-each-split-its-own-copy-of-an-offl.patch
else
  cd llama.cpp
fi
git log --oneline -3
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DLLAMA_BUILD_TESTS=OFF > build-configure.log
# 8 jobs: CUDA template units take ~1 GB each and the laptop has 14 GiB
time cmake --build build -j 8 --target llama-server llama-bench > build.log 2>&1 || { tail -30 build.log; exit 1; }
ls -la build/bin/llama-server
build/bin/llama-server --version 2>&1 | tail -2
