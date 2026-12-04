#!/bin/bash
# read-ahead: first prompt after the page cache is dropped (server started with --no-warmup so that no expert is read before the
# request), master vs up/sched-weight-prefetch with and without GGML_SCHED_NO_WEIGHT_PREFETCH. Q2_K_XL, experts on the CPU, op offload.
# The model fits in RAM here: this only shows how the first read of cold weights behaves.
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
SRC=/root/moe-engine/engine-upstream-base/docs/build.md
run() {  # name, bin variant, env assignment (or "none")
  sync; echo 3 > /proc/sys/vm/drop_caches; sleep 2
  if [ "$3" != none ]; then export "$3"; fi
  bash $H/server-run.sh $U/$2 $1 $M python3 -I $H/prefill_client.py @PORT@ 2048 2 $SRC -- \
    -ngl 99 -fa on -c 4096 -np 1 -b 2048 -ub 512 -cmoe -lm none --no-warmup
  unset GGML_SCHED_NO_WEIGHT_PREFETCH
}
for r in 1 2; do
  run cold-base-$r base none
  run cold-prefetch-on-$r sched-weight-prefetch none
  run cold-prefetch-off-$r sched-weight-prefetch GGML_SCHED_NO_WEIGHT_PREFETCH=1
done
echo PREFETCH-COLD-DONE
