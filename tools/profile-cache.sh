#!/bin/bash
# Nsight Systems profiles of generation with the MoE cache and with the layer split.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/profile-cache.sh
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/check-prompts.jsonl
O=/root/moe-engine/bench/prof; mkdir -p $O
head -1 $P > $O/one-prompt.jsonl
common="-m $M -ngl 99 -fa on -c 4096 -n 160 --no-trace"
BIAS='blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'
configs=("cache4854:-cmoe -lm none --moe-cache-mib 4854" "ncmoe12:-ncmoe 12")
[ "${1:-}" = "bias" ] && configs=("cache4854-bias:-ot $BIAS -cmoe -lm none --moe-cache-mib 4854")
[ "${1:-}" = "gpu" ]  && configs=("cache4854-gpu:-ot $BIAS -cmoe -lm none --moe-cache-mib 4854") && export LLAMA_MOE_CACHE_GPU=1
for cfg in "${configs[@]}"; do
  name=${cfg%%:*}; args=${cfg#*:}
  rm -rf $O/$name $O/$name.nsys-rep $O/$name.sqlite
  nsys profile -t cuda,osrt --cuda-graph-trace=node -s none --cpuctxsw=none \
    -o $O/$name --force-overwrite true --export sqlite \
    $T --prompts $O/one-prompt.jsonl --out $O/$name $common $args > $O/$name.log 2>&1
  echo "$name: exit $?, $(grep -h '^\[' $O/$name.log)"
  ls -la $O/$name.sqlite 2>/dev/null | awk '{print "  sqlite", $5, "bytes"}'
done
