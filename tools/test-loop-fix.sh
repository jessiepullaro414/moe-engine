#!/bin/bash
# The moe-cache-loop fix on this laptop with Inkling 2 Mini UD-Q2_K_XL: no cache (reference output),
# the cache before the fix (engine tree), the cache with the fix (engine-bias tree, branch moe-cache-loop).
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/test-loop-fix.sh [mib]
set -uo pipefail
mib=${1:-1536}
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/loop-fix; mkdir -p $O
common="--no-trace --save-text -lv 4 -m $M -ngl 99 -fa on -c 8192 -ub 256 --no-op-offload -n 512 -cmoe -lm none"
run() {  # name, library dir, extra args
  local name=$1 lib=$2; shift 2
  rm -rf $O/$name
  LD_LIBRARY_PATH=$lib $T --prompts $P --out $O/$name $common "$@" > $O/$name.log 2>&1
  python3 -I -c "
import json,glob
r=[json.load(open(f)) for f in sorted(glob.glob('$O/$name/*.json')) if not f.endswith('summary.json')]
g=sum(x['n_gen'] for x in r); t=sum(x['ms_gen'] for x in r)
print(f'$name: {g} tokens, {1000*g/t:.1f} t/s')"
  grep -h -e 'MoE cache size' -e 'slots (' -e 'ubatch <= 8' -e 'share the slots' $O/$name.log | sed 's/^.*impl: /  /; s/^.*llama_moe_cache: /  /' | sort -u
}
run nocache      /root/moe-engine/engine-bias/build-cuda/bin
run cache-before /root/moe-engine/engine/build-cuda/bin       --moe-cache-mib $mib
run cache-fixed  /root/moe-engine/engine-bias/build-cuda/bin  --moe-cache-mib $mib
python3 -I - "$O" <<'EOF'
import json, glob, sys
o = sys.argv[1]
load = lambda n: {json.load(open(f))["id"]: json.load(open(f))["output_hash"] for f in glob.glob(f"{o}/{n}/*.json") if not f.endswith("summary.json")}
ref = load("nocache")
for n in ("cache-before", "cache-fixed"):
    r = load(n)
    print(f"{n}: same output as no cache on {sum(r[k] == ref[k] for k in ref)}/{len(ref)} prompts")
EOF
