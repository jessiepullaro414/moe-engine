#!/bin/bash
# Phase 17: two worktrees of the b12865 stack tip (branch sched-weight-prefetch of engine-bias), one left as it is
# (the "before" build) and one for the kernel change, each with its own CUDA build, plus logit-hash built against both.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/kernels/setup.sh [build|worktrees|all]
set -uo pipefail
R=/root/moe-engine; H=/mnt/c/Users/root/Project/moe-engine/tools/kernels
TIP=ee8b00af1
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# paths relative to $R in ccache's keys, so the second tree reuses the first tree's objects
export CCACHE_BASEDIR=$R CCACHE_NOHASHDIR=1
what=${1:-all}

if [ "$what" = all ] || [ "$what" = worktrees ]; then
  cd $R/engine-bias
  [ -d $R/engine-kernels-base ] || git worktree add --detach $R/engine-kernels-base $TIP
  [ -d $R/engine-kernels ]      || git worktree add -b inkling-loop-kernels $R/engine-kernels $TIP
fi

build() {  # tree
  local tree=$1 start=$(date +%s)
  cmake -S $tree -B $tree/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DGGML_CCACHE=ON -DLLAMA_CURL=OFF > /dev/null || return 1
  cmake --build $tree/build-cuda -j 6 --target llama-bench llama-server test-backend-ops llama-common > $tree/build-cuda/build.log 2>&1
  local rc=$?
  grep -E 'error|FAILED' $tree/build-cuda/build.log | head -30
  echo "build $tree exit=$rc after $(( $(date +%s) - start )) s"
  [ $rc = 0 ] || return $rc
  cmake -S $H/logit-hash -B $tree/build-lh -G Ninja -DENGINE=$tree -DENGINE_BUILD=$tree/build-cuda > /dev/null && cmake --build $tree/build-lh 2>&1 | tail -2
  cmake -S $H/op-hash -B $tree/build-oh -G Ninja -DENGINE=$tree -DENGINE_BUILD=$tree/build-cuda > /dev/null && cmake --build $tree/build-oh 2>&1 | tail -2
}

case $what in
  all|build) build $R/engine-kernels-base; build $R/engine-kernels ;;
  base)      build $R/engine-kernels-base ;;
  new)       build $R/engine-kernels ;;
esac
echo SETUP-DONE
