#!/bin/bash
# per-split weight copies: GPU compute buffer and prompt-reading speed with all experts on the CPU and op offload (Q2_K_XL),
# master vs up/sched-weight-copies. Prompt: 2048 tokens of docs/build.md, cache off, 3 repetitions (the first one warms up).
#   bash copies-ab.sh [ub...]     default: 256 2048
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
SRC=/root/moe-engine/engine-upstream-base/docs/build.md
ubs=${@:-256 2048}
for ub in $ubs; do
  for v in base sched-weight-copies sched-weight-copies base; do
    bash $H/server-run.sh $U/$v copies-ub$ub-$v $M python3 -I $H/prefill_client.py @PORT@ 2048 3 $SRC -- \
      -ngl 99 -fa on -c 4096 -np 1 -b 2048 -ub $ub -cmoe -lm none
  done
done
echo COPIES-AB-DONE
