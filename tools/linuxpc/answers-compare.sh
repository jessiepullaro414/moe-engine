#!/bin/bash
# Full greedy answers of the 7 benchmark prompts (bench-prompts.jsonl, 512 tokens, temperature 0) from each
# build, with the service's settings, then where each build's answer first differs from the first one's.
#   bash answers-compare.sh NAME:BINDIR NAME:BINDIR ...      e.g. A:~/src/llama.cpp/build/bin M3:~/src-master/m3/build/bin
# Stops the service meanwhile and starts it again. Output: ~/moe-bench/answers-NAME.json
B=~/moe-bench; M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}; port=8110
OT='blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0'
was_active=0; systemctl is-active -q llama-inkling && { was_active=1; sudo systemctl stop llama-inkling; }
for spec in "$@"; do
  n=${spec%%:*}; bin=${spec#*:}; bin=${bin/#\~/$HOME}
  GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c 40960 -np 1 \
    -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 -ot "$OT" -cmoe ${EXTRA:-} > $B/answers-$n.log 2>&1 &
  pid=$!
  for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  python3 - $port $B/bench-prompts.jsonl $B/answers-$n.json <<'PY'
import json, sys, urllib.request
port, prompts, out = sys.argv[1:4]
res = {}
for line in open(prompts):
    p = json.loads(line)
    body = json.dumps({"messages": [{"role": "user", "content": p["text"]}], "max_tokens": 512, "temperature": 0, "seed": 1, "cache_prompt": False}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600))
    m = r["choices"][0]["message"]
    res[p["id"]] = (m.get("reasoning_content") or "") + (m.get("content") or "")
json.dump(res, open(out, "w"))
PY
  kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
done
[ $was_active = 1 ] && sudo systemctl start llama-inkling
python3 - "$@" <<'PY'
import json, os, sys
names = [s.split(":")[0] for s in sys.argv[1:]]
d = {n: json.load(open(os.path.expanduser(f"~/moe-bench/answers-{n}.json"))) for n in names}
ref = names[0]
for n in names[1:]:
    print(f"{n} against {ref} (characters before the first difference, of the answer's length):")
    for k, a in d[ref].items():
        b = d[n][k]; i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
        print(f"  {k:24} {'identical' if a == b else f'differs at {i} of {len(a)}'}")
PY
