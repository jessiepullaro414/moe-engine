#!/bin/bash
# loop patch: Inkling 2 Mini UD-Q2_K_XL, -cmoe --moe-cache-mib 1536, master vs up/moe-cache-loop (A B B A), plus a run without the cache
# as the reference output.
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
common="-ngl 99 -fa on -c 8192 -ub 256 --no-op-offload -n 512 -cmoe -lm none"
bash $H/trace-run.sh $U/base loop-nocache $M $common | head -1
i=0
for v in base moe-cache-loop moe-cache-loop base; do
  i=$((i+1))
  bash $H/trace-run.sh $U/$v loop-$i-$v $M $common --moe-cache-mib 1536
done
echo LOOP-AB-DONE
