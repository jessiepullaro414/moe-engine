#!/bin/bash
# The same edits and questions with the engine's kernels, ours, ours with 8-token drafts, and the same with the build
# that rolls drafts back instead of decoding them twice (ROLLBACK_BIN). In the order A B C D D C B A, so that a warming
# cache or a warming laptop does not favour one of them, with new seeds in the second half. About 2.5 hours.
#   ROLLBACK_BIN=... bash ab-edits.sh
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m3/build/bin}; ROLLBACK_BIN=${ROLLBACK_BIN:-~/src-master/m4/build/bin}; port=8094; out=~/moe-bench/qwen4
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
curl -s -m 5 localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is answering someone; not now"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "ab-edits $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
run() {   # ARM ROUND SEEDS LONG_SEEDS QUESTION_SEEDS
  local lib=$so draft= bin=$BIN; [ $1 = engine ] && lib=; [ $1 = rollback ] && bin=$ROLLBACK_BIN
  [ $1 = drafts -o $1 = rollback ] && draft="--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 8"
  LD_PRELOAD=$lib $bin/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 81920 -np 1 \
    -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe $draft > $out/ab-$1-$2.log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "=== $1, round $2, $(date +%T), $(($(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1) / 1000)) C, $(grep -c 'asm kernels' $out/ab-$1-$2.log) kernel lines"
  SETS="1 2" SEEDS=$3 LONG_SEEDS=$4 QUESTION_SEEDS=$5 python3 service_check.py $port ~/src/llama.cpp/ggml/src ~/moe-bench/long-source.cpp $out/ab-$1-$2.json
  kill $pid; wait $pid 2>/dev/null
}
for arm in engine ours drafts rollback; do run $arm 1 "1 2 3" "1 2" "1 2"; done
for arm in rollback drafts ours engine; do run $arm 2 "4 5 6" "3 4" "3 4"; done
