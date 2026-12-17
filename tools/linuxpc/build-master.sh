#!/bin/bash
# Builds a tree of current llama.cpp master (commit 59b716523, 2026-12-03) beside the service's tree, for
# comparing it with the service's build (phase 18). The service's tree and build are never touched.
# Same cmake options as build-native.sh. A tree is plain master plus any of our patches from
# patches/master-59b716523/ (copied to $ROOT/patches), named by short name and applied in the order given:
#   bash build-master.sh NAME [copies] [anchor] [readahead]
#   bash build-master.sh plain                       -> ~/src-master/plain/build/bin/llama-server
#   bash build-master.sh m3 copies anchor readahead  -> ~/src-master/m3/build/bin/llama-server
#   bash build-master.sh m4 copies anchor readahead rollback   the same with undone drafts not decoded twice (phase 24)
#   bash build-master.sh m5 copies anchor readahead rollback tiles   and the kernels for several tokens (phase 25)
#   bash build-master.sh m6 copies anchor readahead rollback tiles unpack   and the unpacking for the tiles (phase 26)
#   bash build-master.sh m7 copies anchor readahead rollback tiles unpack notools   and no calls when a request allows none (phase 27)
# ROOT=dir to build somewhere else (default ~/src-master). JOBS (default 8; CUDA units take ~1 GB each).
set -euo pipefail
COMMIT=59b716523f1ba73be12a9f0f51eb4c072b7fa523   # full hash: git fetch wants one
ROOT=${ROOT:-$HOME/src-master}
name=$1; shift
declare -A P=( [copies]=0001-ggml-backend-give-each-split-its-own-copy-of-an-offl.patch
               [anchor]=0001-server-keep-the-context-checkpoint-at-the-first-user.patch
               [readahead]=0001-ggml-backend-read-ahead-the-host-weights-that-the-ne.patch
               [rollback]=0001-common-roll-back-drafts-from-ngram-simple-instead-of.patch
               [tiles]=0001-ggml-cpu-let-a-preloaded-kernel-multiply-several-tok.patch
               [unpack]=0001-ggml-cpu-let-a-preloaded-decoder-unpack-the-weights.patch
               [notools]=0001-chat-never-generate-tool_call-for-Qwen-when-tool_cho.patch )
mkdir -p "$ROOT" && cd "$ROOT"
if [ ! -d base/.git ]; then   # one shared object store; each tree is a worktree of it
  mkdir base && git -C base init -q && git -C base remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C base fetch -q --depth 1 origin $COMMIT
  git -C base checkout -q --detach FETCH_HEAD
fi
if [ ! -d "$name" ]; then
  git -C base worktree add -q --detach "$ROOT/$name" $COMMIT
  for p in "$@"; do
    git -C "$ROOT/$name" -c user.name=build -c user.email=build@localhost am -q "$ROOT/patches/${P[$p]}"
  done
fi
cd "$ROOT/$name"
git log --oneline -4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DLLAMA_BUILD_TESTS=OFF > build-configure.log
time cmake --build build -j ${JOBS:-8} --target llama-server llama-bench llama-perplexity > build.log 2>&1 || { tail -30 build.log; exit 1; }
ls -la build/bin/llama-server
build/bin/llama-server --version 2>&1 | tail -2
