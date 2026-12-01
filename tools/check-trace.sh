#!/bin/bash
# Checks moe-trace: same output with and without tracing, the cost of tracing,
# and the same router picks when the experts sit in RAM instead of VRAM.
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/check-prompts.jsonl
O=/root/moe-engine/traces/check
rm -rf $O; mkdir -p $O
common="-m $M -ngl 99 -fa on -c 4096 -b 2048 -ub 512 -n 400"
for run in "plain:--no-trace -ncmoe 10" "trace:-ncmoe 10" "trace-cpu:-ncmoe 24"; do
  name=${run%%:*}; args=${run#*:}
  echo "=== $name ($args)"
  $T --prompts $P --out $O/$name --save-text $common $args 2>$O/$name.log
  grep -e '^\[' $O/$name.log
done
