#!/bin/bash
# IQ4_XS (15.7 GB, larger than the 14 GiB of RAM) streamed from the NVMe, with llama-server's in-RAM
# prompt cache and context checkpoints off, so all free RAM goes to experts. Each setup starts from an
# empty page cache (needs passwordless sudo). BUDGET_MIB 0 = no lock; otherwise moe-pin locks that much
# of the hottest experts (from the profile) first.
#   bash bench-ram.sh BUDGET_MIB [profile]
set -uo pipefail
budget=$1; profile=${2:-~/moe-bench/inkling-profile.txt}
IQ4=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
common="-ub 256 --no-op-offload --cache-ram 0 -ctxcp 0"
exps='ffn_(gate_up|down)_exps\.(weight|scale)'
tag=iq4-nc; [ "$budget" -gt 0 ] && tag=iq4-nc-pin$budget
run() {  # name, args...
  pin=
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
  if [ "$budget" -gt 0 ]; then
    ~/moe-bench/moe-pin $IQ4 $profile $budget > ~/moe-bench/pin-$budget.log 2>&1 &
    pin=$!
    for i in $(seq 1 600); do grep -q -e 'moe-pin: locked' -e 'failed' ~/moe-bench/pin-$budget.log && break; kill -0 $pin 2>/dev/null || break; sleep 1; done
    cat ~/moe-bench/pin-$budget.log
  fi
  bash ~/moe-bench/run-inkling.sh "$@"
  [ -n "$pin" ] && { kill $pin; wait $pin 2>/dev/null; }
}
run $tag-cpu   $IQ4 $common -cmoe
run $tag-loop2 $IQ4 $common -ot "blk\.(6|7)\.$exps=CUDA0" -cmoe
