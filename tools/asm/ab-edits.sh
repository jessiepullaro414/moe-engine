#!/bin/bash
# The same edits and questions with the engine's kernels, ours, ours with 8-token drafts, and the same with the build
# that rolls drafts back instead of decoding them twice (ROLLBACK_BIN). In the order A B C D D C B A, so that a warming
# cache or a warming laptop does not favour one of them, with new seeds in the second half. About 2.5 hours.
#   ROLLBACK_BIN=... bash ab-edits.sh
# Two more arms need the build with the patch expert-tiles (TILES_BIN): tiles = as rollback, with the kernels that take
# 2 to 8 tokens at once; tilescpu = the same, reading prompts with the experts on the CPU (--no-op-offload).
#   ARMS="rollback tiles tilescpu" ROUND1="1 2,1,1" ROUND2="4 5,3,3" bash ab-edits.sh     seeds: short,long,question
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m3/build/bin}; ROLLBACK_BIN=${ROLLBACK_BIN:-~/src-master/m4/build/bin}; TILES_BIN=${TILES_BIN:-~/src-master/m5/build/bin}; port=8094; out=~/moe-bench/qwen4
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
curl -s -m 5 localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is answering someone; not now"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "ab-edits $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
run() {   # ARM ROUND SEEDS LONG_SEEDS QUESTION_SEEDS
  local lib=$so draft= bin=$BIN; [ $1 = engine ] && lib=; [ $1 = rollback ] && bin=$ROLLBACK_BIN
  case $1 in tiles*) bin=$TILES_BIN;; esac
  case $1 in drafts|rollback|tiles*) draft="--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 8";; esac
  [ $1 = tilescpu ] && draft="$draft --no-op-offload"
  LD_PRELOAD=$lib $bin/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 81920 -np 1 \
    -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe $draft > $out/ab-$1-$2.log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "=== $1, round $2, $(date +%T), $(($(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1) / 1000)) C, $(grep -c 'asm kernels' $out/ab-$1-$2.log) kernel lines"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > /tmp/ab-vram & local v=$!
  SETS="1 2" SEEDS=$3 LONG_SEEDS=$4 QUESTION_SEEDS=$5 python3 service_check.py $port ~/src/llama.cpp/ggml/src ~/moe-bench/long-source.cpp $out/ab-$1-$2.json
  kill $v $pid; wait $pid 2>/dev/null; echo "  peak VRAM $(sort -n /tmp/ab-vram | tail -1) MiB"
}
ARMS=${ARMS:-engine ours drafts rollback}; ROUND1=${ROUND1:-1 2 3,1 2,1 2}; ROUND2=${ROUND2:-4 5 6,3 4,3 4}
IFS=, read -r s1 l1 q1 <<< "$ROUND1"; IFS=, read -r s2 l2 q2 <<< "$ROUND2"
for arm in $ARMS; do run $arm 1 "$s1" "$l1" "$q1"; done
for arm in $(echo $ARMS | tr ' ' '\n' | tac); do run $arm 2 "$s2" "$l2" "$q2"; done
