#!/bin/bash
# Isolates the MoE cache's own cost per token: same expert work with and without the cache.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/ab-cache-overhead.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/check-prompts.jsonl
O=/root/moe-engine/bench/ab; mkdir -p $O
common="-m $M -ngl 99 -fa on -c 4096 -n 256 --no-trace"
run() {  # name, env, args...
  local name=$1 env=$2; shift 2
  env $env $T --prompts $P --out $O/$name $common "$@" > $O/$name.log 2>&1
  python3 -I -c "
import json,glob
r=[json.load(open(f)) for f in sorted(glob.glob('$O/$name/*.json')) if not f.endswith('summary.json')]
g=sum(x['n_gen'] for x in r); t=sum(x['ms_gen'] for x in r)
print(f'{\"$name\":34} {g/t*1000:6.1f} t/s  {t/g:6.2f} ms/token')"
}
echo "--- same CPU work, with and without the cache machinery"
run ncmoe24            ""  -ncmoe 24
run ncmoe24-pinned     ""  -ncmoe 24 -lm none
run cache256-cpu1      ""  -cmoe -lm none --moe-cache-mib 256 --moe-cache-cpu-share 1
echo "--- CUDA graphs on/off"
run ncmoe12            ""  -ncmoe 12
run ncmoe12-nographs   GGML_CUDA_DISABLE_GRAPHS=1 -ncmoe 12
run cache4854          ""  -cmoe -lm none --moe-cache-mib 4854
run cache4854-nographs GGML_CUDA_DISABLE_GRAPHS=1 -cmoe -lm none --moe-cache-mib 4854
echo "--- graph splits per decode graph"
for cfg in "ncmoe12:-ncmoe 12" "cache4854:-cmoe -lm none --moe-cache-mib 4854"; do
  name=${cfg%%:*}; args=${cfg#*:}
  GGML_SCHED_DEBUG=1 $T --prompts $P --out $O/splits-$name $common -n 4 $args > $O/splits-$name.log 2>&1
  echo "$name: $(grep -c '## SPLIT' $O/splits-$name.log) SPLIT lines total; $(grep -i -m3 'n_splits\|splits' $O/splits-$name.log | head -3)"
done
grep -h -i 'cuda graph' $O/cache4854.log $O/ncmoe12.log | sort | uniq -c | head
