#!/bin/bash
# IQ4_XS (larger than RAM) with its hot experts locked in RAM by moe-pin, against bench-iq4.sh
# (same server: Ollama's llama-server; iq4-mmap-cpu 4.8 t/s, iq4-loop2 9.3 t/s, both thrashing).
#   bash bench-pin.sh BUDGET_MIB [profile]      needs ulimit -l >= the budget
set -uo pipefail
budget=$1; profile=${2:-~/moe-bench/inkling-profile.txt}
IQ4=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
common="-ub 256 --no-op-offload"
exps='ffn_(gate_up|down)_exps\.(weight|scale)'
echo "memlock limit: $(ulimit -l) KiB, budget $budget MiB"
~/moe-bench/moe-pin $IQ4 $profile $budget > ~/moe-bench/pin-$budget.log 2>&1 &
pin=$!
for i in $(seq 1 600); do grep -q -e 'moe-pin: locked' -e 'failed' ~/moe-bench/pin-$budget.log && break; kill -0 $pin 2>/dev/null || break; sleep 1; done
cat ~/moe-bench/pin-$budget.log
free -h | head -2
bash ~/moe-bench/run-inkling.sh iq4-pin$budget-cpu   $IQ4 $common -cmoe
bash ~/moe-bench/run-inkling.sh iq4-pin$budget-loop2 $IQ4 $common -ot "blk\.(6|7)\.$exps=CUDA0" -cmoe
kill $pin; wait $pin 2>/dev/null
