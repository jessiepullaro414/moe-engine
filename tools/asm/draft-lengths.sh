#!/bin/bash
# Which draft length is worth it for an agent's edits: service_check.py's two short edits with 8 seeds, our kernels,
# the service's settings. Also counts a known slip of the model (37*1024*1024 after two file reads) per setting.
#   bash draft-lengths.sh
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m3/build/bin}; port=8094; out=~/moe-bench/qwen4
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
curl -s -m 5 localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is answering someone; not now"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "draft lengths $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
run() {   # NAME SLIP_RUNS args...
  local name=$1 slips=$2 bad=0; shift 2
  LD_PRELOAD=$so $BIN/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 81920 -np 1 \
    -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe "$@" > $out/len-$name.log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "=== $name $*"
  SEEDS="1 2 3 4 5 6 7 8" LONG_SEEDS= QUESTION_SEEDS= python3 service_check.py $port ~/src/llama.cpp/ggml/src ~/moe-bench/long-source.cpp $out/len-$name.json > $out/len-$name.txt
  python3 - $out/len-$name.json <<'PY'
import json, sys
R = json.load(open(sys.argv[1]))
for k in ("rename", "comments"):
    r = [x for x in R if x["task"] == k]; n = sum(x["n"] for x in r); s = sum(x["n"] / x["tps"] for x in r)
    print(f"  {k:9} {n / s:5.1f} t/s ({min(x['tps'] for x in r):.1f}-{max(x['tps'] for x in r):.1f})  right {sum(x['ok'] for x in r)}/{len(r)}  drafts {sum(x['accepted'] for x in r)}/{sum(x['drafts'] for x in r)}  {n} tokens")
PY
  for i in $(seq 1 $slips); do python3 ~/moe-bench/toolcall_check.py $port | grep -q "FAIL  two files" && bad=$((bad + 1)); done
  [ $slips -gt 0 ] && echo "  arithmetic slips: $bad of $slips"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
}
d() { echo --spec-type ngram-simple --spec-ngram-simple-size-n $1 --spec-ngram-simple-size-m $2; }
run none-1 20
run n8m4   0 $(d 8 4)
run n8m8   0 $(d 8 8)
run n8m24  20 $(d 8 24)
run n16m8  0 $(d 16 8)
run n16m16 0 $(d 16 16)
run none-2 0
