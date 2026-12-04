#!/bin/bash
# Incremental rebuild of the new tree (after an edit of inkling2.cu), then one profile-kernels.sh run of it.
#   bash rebuild-new.sh NAME [tokens]
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); R=/root/moe-engine
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CCACHE_BASEDIR=$R CCACHE_NOHASHDIR=1
cmake --build $R/engine-kernels/build-cuda -j 6 --target llama-bench test-backend-ops > $R/engine-kernels/build-cuda/build.log 2>&1 || { grep -E 'error' $R/engine-kernels/build-cuda/build.log | head; exit 1; }
bash $H/profile-kernels.sh $R/engine-kernels $1 ${2:-32} | grep -E 'llama-bench|depth_mix|loop_ctrl|three|q8_0'
