#!/bin/bash
# The coding check (tools/quality/codecheck.py) on Qwen4 with thinking, Qwen4 without, then on the Inkling
# service. Stops the service for the Qwen4 runs and starts it again; takes ~/moe-bench/agent.lock.
#   nohup bash qwen4-codecheck-chain.sh > ~/moe-bench/qwen4/chain.out 2>&1 &
# TEMP=0 (greedy) or default (each model's own sampling), SEEDS="1 2", TOK= tokens per answer (8000),
# TAG= suffix of the result directories (~/moe-bench/qwen4/check-MODEL-TAG-sSEED).
set -uo pipefail
B=~/moe-bench; Q=$B/qwen4
export TEMP=${TEMP:-0}
SEEDS=${SEEDS:-1}; TOK=${TOK:-8000}; TAG=${TAG:-greedy}
[ -e $B/agent.lock ] && { echo "locked: $(cat $B/agent.lock)"; exit 1; }
echo "qwen4 codecheck chain $(date)" > $B/agent.lock
sudo systemctl stop llama-inkling
check() {  # port, model name
  for s in $SEEDS; do
    echo "--- $2, TEMP=$TEMP, seed $s"
    SEED=$s python3 $B/codecheck.py $1 $Q/check-$2-$TAG-s$s $TOK
  done
}
run() {
  name=$1; shift
  CTX=40960 PASSES=0 KEEP=1 bash $B/bench-qwen4.sh $name -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
    -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0' "$@" | head -1
  check 8093 $name
  pkill -f '[l]lama-server.*--port 8093'
  while pgrep -f '[l]lama-server.*--port 8093' > /dev/null; do sleep 1; done
}
run qwen4-think
run qwen4-nothink --reasoning off
sudo systemctl start llama-inkling
for i in $(seq 1 300); do curl -sf -m 2 localhost:8080/health > /dev/null && break; sleep 1; done
check 8080 inkling
rm -f $B/agent.lock
echo CHAIN DONE
