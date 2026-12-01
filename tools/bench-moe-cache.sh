#!/bin/bash
# Upstream MoE cache vs --n-cpu-moe on the coding subset (one prompt per family),
# generation speed with the cache kept warm across prompts in one process.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/bench-moe-cache.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/moe-cache; mkdir -p $O
common="-m $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 --no-trace"
run() {  # name, args...
  local name=$1; shift
  echo "=== $name: $*"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/$name.vram &
  local nv=$!
  $T --prompts $P --out $O/$name $common "$@" 2>$O/$name.log
  kill $nv
  grep -e '^\[' $O/$name.log | sed 's/^/  /'
  grep -i -e 'moe.cache' $O/$name.log | grep -v -i 'graph' | head -3 | sed 's/^/  log: /'
  python3 -I -c "
import json,glob
r=[json.load(open(f)) for f in sorted(glob.glob('$O/$name/*.json')) if not f.endswith('summary.json')]
g=sum(x['n_gen'] for x in r); t=sum(x['ms_gen'] for x in r)/1000
print(f'  TOTAL gen {g} tokens, {g/t:.1f} t/s; peak VRAM $(sort -n $O/$name.vram | tail -1) MiB')"
}
run ncmoe12      -ncmoe 12
run ncmoe10      -ncmoe 10
run cache4854    -cmoe -lm none --moe-cache-mib 4854
run cache4854s50 -cmoe -lm none --moe-cache-mib 4854 --moe-cache-cpu-share 0.5
run cache4045    -cmoe -lm none --moe-cache-mib 4045
run cache5663    -cmoe -lm none --moe-cache-mib 5663
