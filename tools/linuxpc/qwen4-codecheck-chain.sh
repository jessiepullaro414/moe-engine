#!/bin/bash
# The coding check (tools/quality/codecheck.py) on Qwen4 with thinking, Qwen4 without, then on the Inkling
# service, which is started again at the end. The caller has stopped the service and holds the lock.
#   nohup bash qwen4-codecheck-chain.sh > ~/moe-bench/qwen4/chain.out 2>&1 &
set -uo pipefail
B=~/moe-bench; Q=$B/qwen4
run() {
  name=$1; shift
  CTX=40960 PASSES=0 KEEP=1 bash $B/bench-qwen4.sh $name -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
    -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0' "$@" | head -3
  python3 $B/codecheck.py 8093 $Q/check-$name
  pkill -f '[l]lama-server.*--port 8093'
  while pgrep -f '[l]lama-server.*--port 8093' > /dev/null; do sleep 1; done
}
run think
run nothink --reasoning off
sudo systemctl start llama-inkling
for i in $(seq 1 300); do curl -sf -m 2 localhost:8080/health > /dev/null && break; sleep 1; done
echo "=== inkling service"
python3 $B/codecheck.py 8080 $Q/check-inkling
rm -f $B/agent.lock
echo CHAIN DONE
