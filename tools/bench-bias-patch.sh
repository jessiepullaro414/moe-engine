#!/bin/bash
# The moe-cache-bias patch (engine-bias tree): plain -cmoe, no -ot override, on the coding subset.
# Compared with tools/bench-bias.sh (unpatched, -ot keeps the biases on the GPU) and the unpatched -cmoe runs.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/bench-bias-patch.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
export LD_LIBRARY_PATH=/root/moe-engine/engine-bias/build-cuda/bin   # the patched libllama, ahead of moe-trace's runpath
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/bias-patch; mkdir -p $O
for mib in 4045 4854 5663; do
  name=cache$mib
  rm -rf $O/$name
  $T --prompts $P --out $O/$name --no-trace -lv 4 -m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 \
    -cmoe -lm none --moe-cache-mib $mib > $O/$name.log 2>&1
  python3 -I - "$O/$name" "/root/moe-engine/bench/bias/$name" "/root/moe-engine/bench/moe-cache-trace/$name" <<'EOF'
import json, glob, sys
load = lambda d: {json.load(open(f))["id"]: json.load(open(f)) for f in glob.glob(d + "/*.json") if not f.endswith("summary.json")}
a, b, c = (load(d) for d in sys.argv[1:4])
tps = lambda r: sum(x["n_gen"] for x in r.values()) / (sum(x["ms_gen"] for x in r.values()) / 1000)
same = lambda x, y: sum(x[k]["output_hash"] == y[k]["output_hash"] for k in x if k in y)
print(f"{sys.argv[1].split('/')[-1]}: patched -cmoe {tps(a):.1f} t/s | unpatched with -ot {tps(b):.1f} | unpatched -cmoe {tps(c):.1f}; "
      f"same output as -ot run {same(a, b)}/{len(a)}, as unpatched -cmoe {same(a, c)}/{len(a)}")
EOF
  grep -h -e 'MoE cache size' -e 'ubatch <= 8' $O/$name.log | sed 's/^.*impl: /  /; s/^.*llama_moe_cache: /  /'
  grep -h 'sched_reserve: graph' $O/$name.log | tail -1 | sed 's/^.*splits/  splits/'
done
