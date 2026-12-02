#!/bin/bash
# Where a generated token's time goes, at short and long context: the profiling build
# (~/src/llama.cpp-prof with sched_profile_patch.py + sched_profile_decode_patch.py), the service's
# settings unless args are given. Generates 320 tokens after a ~100-token prompt, then after a
# ~12,000-token one, and prints the "decode profile" lines (averages over 32 tokens).
#   bash profile-decode.sh NAME [llama-server args...]
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=~/src/llama.cpp-prof/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
args=("$@"); [ ${#args[@]} -eq 0 ] && args=(-t 8 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -ot "blk\.(6)\.$E=CUDA0" -cmoe)
port=8097
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_SCHED_PROFILE=1 GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on \
  -c 32768 -np 1 -lv 4 --cache-ram 0 -ctxcp 0 "${args[@]}" > $B/pdec-$name.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $name: ${args[*]}"
python3 - $port ~/src/llama.cpp/ggml/src/ggml-backend.cpp <<'EOF'
import json, sys, urllib.request
port, src = sys.argv[1], sys.argv[2]
code = open(src).read()
def run(label, prompt):
    body = {"prompt": prompt, "n_predict": 320, "cache_prompt": False, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
    print(f"  {label}: prompt {t['prompt_n']} tokens, generated {t['predicted_n']} at {t['predicted_per_second']:.2f} t/s", flush=True)
    with open(f"/tmp/pdec-marker", "a") as f: f.write(label + "\n")
run("warm-up", "// " + code[:2000])
run("short", "// Explain this function.\n" + code[:400])
run("long", "// Explain this file.\n" + code[:44000])
EOF
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
# decode lines in order: the first ~10 per run belong to that run's generation
grep -o -E 'decode profile.*|sched profile:.*' $B/pdec-$name.log | sed 's/ms0\.[0-9.]* I ,/ms,/g; s/ms0\.[0-9.]* I *$/ms/' | sed 's/^/  /'
[ $was_active = 1 ] && sudo systemctl start llama-inkling
