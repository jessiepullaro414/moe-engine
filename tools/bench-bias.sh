#!/bin/bash
# MoE cache with gpt-oss's expert biases kept on the GPU (-ot before -cmoe), on the coding subset.
# Compare with tools/bench-moe-cache-trace.sh (biases in host memory, the -cmoe default).
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/bench-bias.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/bias; mkdir -p $O
BIAS='blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'
for mib in 4045 4854 5663; do
  name=cache$mib
  rm -rf $O/$name
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/$name.vram &
  nv=$!
  $T --prompts $P --out $O/$name --no-trace -lv 4 -m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 \
    -ot "$BIAS" -cmoe -lm none --moe-cache-mib $mib > $O/$name.log 2>&1
  kill $nv
  python3 -I - "$O/$name" "/root/moe-engine/bench/moe-cache-trace/$name" "$(sort -n $O/$name.vram | tail -1)" <<'EOF'
import json, glob, sys
new, old, vram = sys.argv[1], sys.argv[2], sys.argv[3]
load = lambda d: {json.load(open(f))["id"]: json.load(open(f)) for f in glob.glob(d + "/*.json") if not f.endswith("summary.json")}
a, b = load(new), load(old)
g = sum(x["n_gen"] for x in a.values()); t = sum(x["ms_gen"] for x in a.values()) / 1000
gb = sum(x["n_gen"] for x in b.values()); tb = sum(x["ms_gen"] for x in b.values()) / 1000
same = sum(a[k]["output_hash"] == b[k]["output_hash"] for k in a if k in b)
print(f"{new.split('/')[-1]}: {g / t:.1f} t/s with biases on the GPU vs {gb / tb:.1f} before "
      f"(+{100 * (g / t) / (gb / tb) - 100:.0f}%); same output on {same}/{len(a)} prompts; peak VRAM {vram} MiB")
EOF
  grep -h 'llama_moe_cache: ubatch <= 8' $O/$name.log | sed 's/^.*ubatch/  ubatch/'
  grep -h 'sched_reserve: graph' $O/$name.log | tail -1 | sed 's/^.*splits/  splits/'
done
