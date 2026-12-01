#!/bin/bash
# Upstream MoE cache on the coding subset, with its routing trace (LLAMA_MOE_CACHE_TRACE)
# and hit statistics (-lv 4), for calibrating the replay (analysis/upstream_replay.py).
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/bench-moe-cache-trace.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/moe-cache-trace; mkdir -p $O
for mib in 4045 4854 5663; do
  name=cache$mib
  rm -rf $O/$name $O/$name.trace
  LLAMA_MOE_CACHE_TRACE=$O/$name.trace $T --prompts $P --out $O/$name --no-trace -lv 4 \
    -m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -cmoe -lm none --moe-cache-mib $mib > $O/$name.log 2>&1
  python3 -I -c "
import json,glob
r=[json.load(open(f)) for f in sorted(glob.glob('$O/$name/*.json')) if not f.endswith('summary.json')]
g=sum(x['n_gen'] for x in r); t=sum(x['ms_gen'] for x in r)/1000
json.dump({'mib': $mib, 'tokens': g, 'ms': t*1000}, open('$O/$name.json','w'))
print(f'$name: {g} tokens, {g/t:.1f} t/s')"
  grep -h 'llama_moe_cache: ubatch' $O/$name.log | sed 's/^/  /'
done
