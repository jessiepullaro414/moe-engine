#!/bin/bash
# The several-token kernels in the real server: reading prompts with the experts on the CPU (--no-op-offload), and
# what a step of T tokens costs. Needs a build with the patch expert-tiles.
#   BIN=~/src-master/m5/build/bin bash multi-server.sh [prompt] [steps] [hist] [unpack] [profile]
# Arms: one = our kernels, a token at a time; multi = 2 to 8 at once below 8 tokens an expert, llama.cpp's 16-token
# tiles from 8 up; all = ours for any number (GGML_CPU_TILED_MM=0); gpu = the experts copied to the GPU.
# unpack compares the tiles' weights unpacked by llama.cpp's C and by our decoders, needs the patch unpack too (m6):
# before = the build without it (BEFORE, default m5), c = BIN with ASM_UNPACK=0, ours = BIN.
# profile = where the CPU time goes while it reads a prompt, before and ours, with perf.
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m5/build/bin}; BEFORE=${BEFORE:-~/src-master/m5/build/bin}; port=8094; log=/tmp/multi-server.log
M=${MODEL:-$(ls ~/models/qwen4-35b-a3b/*00001*.gguf)}
curl -s localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is busy"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "multi-server $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
run() { # arm, ub, what, context
  local arm=$1 ub=$2 what=$3 e=() f=(--no-op-offload) bin=$BIN
  case $arm in one) e=(ASM_MULTI=0);; multi) ;; all) e=(GGML_CPU_TILED_MM=0);; hist) e=(GGML_CPU_TILED_MM=0 ASM_HIST=1);; gpu) e=(ASM_MULTI=0); f=();;
    before) bin=$BEFORE;; c) e=(ASM_UNPACK=0);; ours) ;; esac
  env LD_PRELOAD=$so "${e[@]}" $bin/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${4:-81920} -np 1 \
    -b 2048 -ub $ub -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 0 --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -cmoe "${f[@]}" > $log 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || { echo "$arm: did not start"; tail -3 $log; return; }; sleep 1; done
  [ -n "${PROFILE:-}" ] && (sleep 26; sudo perf record -q -F 499 -p $pid -o /tmp/multi-$arm.perf -- sleep 16 > /dev/null 2>&1) &
  python3 - $port $arm $ub $what ~/moe-bench/long-source.cpp <<'PY'
import hashlib, json, sys, urllib.request
port, arm, ub, what, src = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], open(sys.argv[5], errors="replace").read()
def post(text, n):
    b = {"prompt": text, "n_predict": n, "temperature": 0, "cache_prompt": False, "n_probs": 5}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
if what == "prompt":                # the first read warms the page cache and isn't counted
    post(src[60000:75000], 1)
    out = [post(src[a:a + 26000], 48) for a in (0, 30000)]
    n, ms = sum(o["timings"]["prompt_n"] for o in out), sum(o["timings"]["prompt_ms"] for o in out)
    probs = hashlib.sha1(json.dumps([o["completion_probabilities"] for o in out]).encode()).hexdigest()[:10]
    print(f"{arm:6} ub {ub:4}  {n} tokens  {1000 * n / ms:6.1f} t/s  ({' '.join('%.1f' % o['timings']['prompt_per_second'] for o in out)})  text and probabilities {probs}", flush=True)
else:
    ms = [post(src[20000:22600], 1)["timings"] for _ in range(4)]
    ms = [t["prompt_ms"] / t["prompt_n"] * ub for t in ms]
    print(f"{arm:6} step of {ub:2}  {min(ms[1:]):6.1f} ms  (passes {' '.join('%.1f' % m for m in ms)})", flush=True)
PY
  kill $pid; wait $pid 2>/dev/null
  [ $arm = hist ] && sed -n '/products by tokens/,$p' $log
}
for part in ${@:-prompt steps}; do case $part in
  prompt) for a in gpu one multi all all multi one gpu; do run $a 256 prompt; done ;;
  steps)  for T in 2 4 6 9; do for a in one multi multi one; do run $a $T steps 8192; done; done ;;
  unpack) for a in before c ours ours c before; do run $a 256 prompt; done ;;
  profile) for a in before ours; do PROFILE=1 run $a 256 prompt; echo "--- $a"
      sudo perf report -i /tmp/multi-$a.perf --no-children -s symbol --stdio 2>/dev/null | grep -E '^ +[0-9]' | head -${TOP:-16}; sudo rm -f /tmp/multi-$a.perf; done ;;
  hist)   for T in 4 9 64 256; do run hist $T steps 8192; done ;;
esac; done
