#!/bin/bash
# Drafting from text already in the conversation (--spec-type ngram-simple, no draft model) on Qwen4, with the
# engine's kernels and with ours. Drafts stay under 32 tokens: longer batches send the experts over PCIe.
#   bash draft-test.sh           order: none, drafts, drafts, none
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m3/build/bin}; port=8094; out=~/moe-bench/qwen4
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
curl -s -m 5 localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is answering someone; not now"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "draft test $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
run() {   # NAME engine|ours args...
  local name=$1 arm=$2; shift 2
  LD_PRELOAD=$([ $arm = ours ] && echo $so) $BIN/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 81920 -np 1 \
    -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe "$@" > $out/draft-$name.log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "=== $name ($arm kernels) $*"
  python3 draft_client.py $port ~/src/llama.cpp/ggml/src/ggml-backend.cpp $out/draft-$name.json || grep -iE "error|out of memory|abort" $out/draft-$name.log | tail -3
  echo "  VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
}
d() { echo --spec-type ngram-simple --spec-ngram-simple-size-n $1 --spec-ngram-simple-size-m $2; }
run none-engine engine
run none-ours-1 ours
run n8m8-ours   ours   $(d 8 8)
run n8m16-ours  ours   $(d 8 16)
run n8m24-ours  ours   $(d 8 24)
run n8m16-engine engine $(d 8 16)
run none-ours-2 ours
