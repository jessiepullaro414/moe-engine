#!/bin/bash
# Builds moe-trace (tools/moe-trace) against a built llama.cpp tree and copies the binaries to one folder.
#   bash build-upstream.sh TREE DEST     e.g. /root/moe-engine/engine-upstream-base /root/moe-engine/up-bin/base
set -euo pipefail
tree=$1; dest=$2
mkdir -p $dest; rm -rf $dest/*
cp -a $tree/build-cuda/bin/. $dest/
cmake -S /mnt/c/Users/root/Project/moe-engine/tools/moe-trace -B $dest-trace -G Ninja -DENGINE=$tree -DENGINE_BUILD=$tree/build-cuda > /dev/null
cmake --build $dest-trace
cp $dest-trace/moe-trace $dest/moe-trace-bin
