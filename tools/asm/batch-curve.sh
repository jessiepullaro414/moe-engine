#!/bin/bash
# What a step of T tokens costs, T = 1..8, with the engine's kernels and with ours: the number that decides
# whether drafting tokens pays. Real code read T tokens at a time (-ub T), so consecutive tokens share experts
# the way generated ones do. Below 32 tokens llama.cpp keeps the experts on the CPU, as when generating.
#   bash batch-curve.sh [T...]
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m3/build/bin}; port=8094; log=/tmp/batch-curve.log
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "batch curve $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
for T in ${@:-1 2 3 4 6 8}; do for arm in engine ours; do
  LD_PRELOAD=$([ $arm = ours ] && echo $so) $BIN/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 8192 -np 1 \
    -b 2048 -ub $T -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 0 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe > $log 2>&1 &
  pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 - $port $T $arm ~/moe-bench/long-source.cpp <<'PY'
import json, sys, urllib.request
port, T, arm, src = sys.argv[1], int(sys.argv[2]), sys.argv[3], open(sys.argv[4], errors="replace").read()
ms = []
for i in range(3):
    b = {"prompt": src[20000:22600], "n_predict": 1, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r, timeout=900))["timings"]
    ms.append(t["prompt_ms"] / t["prompt_n"] * T)
print(f"T={T} {arm:6} step {min(ms[1:]):6.1f} ms  (passes {' '.join('%.1f' % m for m in ms)}; {t['prompt_n']} tokens)", flush=True)
PY
  kill $pid; wait $pid 2>/dev/null
done; done
