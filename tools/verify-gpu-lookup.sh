#!/bin/bash
# Checks the device lookups on a prompt whose output changed: cache contents against the host experts,
# and whether host lookups are themselves repeatable on that prompt.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/verify-gpu-lookup.sh [mib]
set -uo pipefail
mib=${1:-4045}
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
O=/root/moe-engine/bench/verify; mkdir -p $O
BIAS='blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'
id=$(python3 -I - "/root/moe-engine/bench/gpu-lookup/cache$mib" "/root/moe-engine/bench/bias/cache$mib" <<'EOF'
import json, glob, sys
load = lambda d: {json.load(open(f))["id"]: json.load(open(f)) for f in glob.glob(d + "/*.json") if not f.endswith("summary.json")}
a, b = load(sys.argv[1]), load(sys.argv[2])
diff = [k for k in sorted(a) if a[k]["output_hash"] != b[k]["output_hash"]]
print(diff[0] if diff else "")
EOF
)
[ -z "$id" ] && { echo "no differing prompt at $mib MiB"; exit 0; }
echo "prompt: $id"
grep "\"$id\"" /mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl > $O/p.jsonl
common="--no-trace --save-text -lv 4 -m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -ot $BIAS -cmoe -lm none --moe-cache-mib $mib"
for run in host1 host2 gpu; do
  rm -rf $O/$run
  env=""; [ $run = gpu ] && env="LLAMA_MOE_CACHE_GPU=1 LLAMA_MOE_CACHE_GPU_VERIFY=64"
  env $env $T --prompts $O/p.jsonl --out $O/$run $common > $O/$run.log 2>&1
  echo "$run: $(grep -h '^\[' $O/$run.log)"
done
grep -h 'verify after' $O/gpu.log | sed 's/^.*llama_moe_cache: /  /'
python3 -I - "$O" "$id" <<'EOF'
import json, sys
o, pid = sys.argv[1], sys.argv[2]
t = {r: json.load(open(f"{o}/{r}/{pid}.json"))["output"] for r in ("host1", "host2", "gpu")}
def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n if n < max(len(a), len(b)) else None
print("host1 vs host2: first difference at char", first_diff(t["host1"], t["host2"]))
d = first_diff(t["host1"], t["gpu"])
print("host1 vs gpu:   first difference at char", d, "of", len(t["host1"]))
if d is not None:
    print("  host:", repr(t["host1"][max(0, d - 80):d + 80]))
    print("  gpu: ", repr(t["gpu"][max(0, d - 80):d + 80]))
EOF
