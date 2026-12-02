#!/bin/bash
# Do the published steps reproduce the service? Builds llama.cpp from scratch into a separate
# directory with build-native.sh (b12865 + the patches from the GitHub repo), then runs the same
# greedy requests through that build and through the service's build, with the service's settings,
# and compares the answers. Stops llama-inkling.service meanwhile.
#   bash repro-check.sh
set -uo pipefail
B=~/moe-bench
R=$B/repro-src
rm -rf $R
SRC=$R bash $B/build-native.sh > $B/repro-build.log 2>&1 || { echo "fresh build FAILED"; tail -20 $B/repro-build.log; exit 1; }
echo "fresh build: $(git -C $R/llama.cpp log --oneline | head -6 | tr '\n' ';')"
echo "service build: $(git -C ~/src/llama.cpp log --oneline | head -6 | tr '\n' ';')"
diff <(git -C $R/llama.cpp diff a346a49 HEAD) <(git -C ~/src/llama.cpp diff a346a49 HEAD) > /dev/null \
  && echo "source: identical to the service's tree (release b12865 + the same patches)" || echo "source: DIFFERS"
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
E='ffn_(gate_up|down)_exps\.(weight|scale)'
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
for which in service fresh; do
  bin=~/src/llama.cpp/build/bin; [ $which = fresh ] && bin=$R/llama.cpp/build/bin
  GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m $M --port 8101 --host 127.0.0.1 -ngl 99 -fa on -c 32768 -np 1 \
    -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 6 -ot "blk\.(6)\.$E=CUDA0" -cmoe > $B/repro-$which.log 2>&1 &
  pid=$!
  for i in $(seq 1 300); do curl -sf localhost:8101/health > /dev/null && break; sleep 1; done
  python3 - <<'EOF' | sed "s/^/  $which: /"
import hashlib, json, urllib.request
code = open("/home/base/src/llama.cpp/ggml/src/ggml-backend.cpp").read()
for name, prompt in [("short", "// Explain this function.\n" + code[:400]), ("long", "// Explain this code.\n" + code[:9000])]:
    body = {"prompt": prompt, "n_predict": 128, "cache_prompt": False, "temperature": 0}
    req = urllib.request.Request("http://127.0.0.1:8101/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    print(name, r["timings"]["prompt_n"], "tokens,", hashlib.sha256(r["content"].encode()).hexdigest()[:12])
EOF
  kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
done
[ $was_active = 1 ] && sudo systemctl start llama-inkling
