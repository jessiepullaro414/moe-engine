#!/bin/bash
# Phase 23: the stock Qwen4 file, Huihui's abliterated file (same UD-Q2_K_XL recipe) and the stock file with
# AtomicChat's abliteration LoRA, each on a temporary server with the 41k setup and thinking off:
# speed (bench-qwen4.sh, 2 passes), refusals (refusal_check.py), tool calls (toolcall_check.py) and the
# coding check (codecheck.py, greedy). Stops the Qwen4 service and starts it again; takes ~/moe-bench/agent.lock.
#   nohup bash abliteration-chain.sh > ~/moe-bench/p23/chain.out 2>&1 &
# TESTS="refusal tools code" (default) picks the tests after the speed bench; ONLY="base lora" runs a subset; lora18 is the adapter at the 1.8 its card gives (not in the default set).
set -uo pipefail
B=~/moe-bench; O=$B/p23; mkdir -p $O
TESTS=${TESTS:-refusal tools code}
STOCK=~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
ABL=~/models/qwen4-abliterated/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
LORA=~/models/qwen4-uncensored-lora/Qwen4-35B-A3B-Uncensored-LoRA.gguf
[ -e $B/agent.lock ] && ! grep -q p23 $B/agent.lock && { echo "locked: $(cat $B/agent.lock)"; exit 1; }
echo "p23 abliteration chain $(date)" > $B/agent.lock
sudo systemctl stop llama-qwen4 llama-inkling
variant() {  # name, model, extra server args
  name=$1; model=$2; shift 2
  echo "##### $name $(date +%T)"
  MODEL=$model CTX=40960 PASSES=2 KEEP=1 bash $B/bench-qwen4.sh p23-$name -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 \
    --cache-ram 0 -ctxcp 3 --reasoning off -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0' "$@" > $O/bench-$name.txt 2>&1
  head -1 $O/bench-$name.txt   # the whole bench output is in the file: a pipe to head here cut the bench short
  if curl -sf -m 2 localhost:8093/health > /dev/null; then
    case " $TESTS " in *" refusal "*) python3 -I $B/refusal_check.py http://127.0.0.1:8093/v1 qwen4 $B/refusal-prompts.jsonl $O/refusal-$name.json 400 | tail -1 ;; esac
    case " $TESTS " in *" tools "*) python3 -I $B/toolcall_check.py 8093 qwen4 > $O/toolcall-$name.txt 2>&1; grep -E "PASS|FAIL" $O/toolcall-$name.txt ;; esac
    case " $TESTS " in *" code "*) TEMP=0 SEED=1 python3 $B/codecheck.py 8093 $O/check-$name 8000 | tail -3 ;; esac
  fi
  pkill -f '[l]lama-server.*--port 8093'
  while pgrep -f '[l]lama-server.*--port 8093' > /dev/null; do sleep 1; done
  pkill -f '[n]vidia-smi --query-gpu=memory.used' || true
}
for v in ${ONLY:-base abliterated lora}; do
  case $v in
    base) variant base $STOCK ;;
    abliterated) variant abliterated $ABL ;;
    lora) variant lora $STOCK --lora $LORA ;;                  # the adapter at scale 1.0
    lora18) variant lora18 $STOCK --lora-scaled $LORA:1.8 ;;    # the scale its model card gives
  esac
done
sudo systemctl start llama-qwen4
for i in $(seq 1 300); do curl -sf -m 2 localhost:8080/health > /dev/null && break; sleep 1; done
rm -f $B/agent.lock
echo "CHAIN DONE $(date +%T)"
