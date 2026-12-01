#!/bin/bash
# Device-side MoE cache lookups (LLAMA_MOE_CACHE_GPU=1, branch expert-cache-gpu) on the coding subset,
# against tools/bench-bias.sh (same flags, host lookups). Pass "smoke" for one short prompt only.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/bench-gpu-lookup.sh [smoke]
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
O=/root/moe-engine/bench/gpu-lookup; mkdir -p $O
BIAS='blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'
if [ "${1:-}" = "smoke" ]; then
  P=/root/moe-engine/bench/prof/one-prompt.jsonl
  for mode in host gpu; do
    env=""; [ $mode = gpu ] && env="LLAMA_MOE_CACHE_GPU=1"
    rm -rf $O/smoke-$mode
    env $env $T --prompts $P --out $O/smoke-$mode --no-trace --save-text -lv 4 -m $M -ngl 99 -fa on -c 4096 -n 64 \
      -ot "$BIAS" -cmoe -lm none --moe-cache-mib 4854 > $O/smoke-$mode.log 2>&1
    echo "$mode: exit $? $(grep -h '^\[' $O/smoke-$mode.log)"
    grep -h -e 'LLAMA_MOE_CACHE_GPU' -e 'ubatch <= 8' -e 'sched_reserve: graph' -e 'ABORT\|error' $O/smoke-$mode.log | sed 's/^/  /' | head -6
  done
  python3 -I -c "
import json
a=json.load(open('$O/smoke-host/check-c-ringbuf.json')); b=json.load(open('$O/smoke-gpu/check-c-ringbuf.json'))
print('same output:', a['output']==b['output'])
print('host:', repr(a['output'][:160])); print('gpu: ', repr(b['output'][:160]))"
  exit 0
fi
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
for mib in 4045 4854 5663; do
  name=cache$mib
  rm -rf $O/$name
  LLAMA_MOE_CACHE_GPU=1 $T --prompts $P --out $O/$name --no-trace -lv 4 -m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 \
    -ot "$BIAS" -cmoe -lm none --moe-cache-mib $mib > $O/$name.log 2>&1
  python3 -I - "$O/$name" "/root/moe-engine/bench/bias/$name" <<'EOF'
import json, glob, sys
new, old = sys.argv[1], sys.argv[2]
load = lambda d: {json.load(open(f))["id"]: json.load(open(f)) for f in glob.glob(d + "/*.json") if not f.endswith("summary.json")}
a, b = load(new), load(old)
tps = lambda r: sum(x["n_gen"] for x in r.values()) / (sum(x["ms_gen"] for x in r.values()) / 1000)
same = sum(a[k]["output_hash"] == b[k]["output_hash"] for k in a if k in b)
print(f"{new.split('/')[-1]}: {tps(a):.1f} t/s with device lookups vs {tps(b):.1f} with host lookups "
      f"({100 * tps(a) / tps(b) - 100:+.0f}%); same output on {same}/{len(a)} prompts")
EOF
  grep -h 'ubatch <= 8' $O/$name.log | sed 's/^.*ubatch/  ubatch/'
  grep -h 'sched_reserve: graph' $O/$name.log | tail -1 | sed 's/^.*splits/  splits/'
done
