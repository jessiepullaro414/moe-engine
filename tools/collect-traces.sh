#!/bin/bash
# Traces every prompt in benchmarks/prompts.jsonl with gpt-oss-20b (greedy).
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/collect-traces.sh [name]
# -ncmoe 12 (not 10) leaves VRAM for the 8k context; router picks don't depend on it.
set -uo pipefail
name=${1:-coding-v1}
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/prompts.jsonl
O=/root/moe-engine/traces/$name
mkdir -p $O
cp $P $O/prompts.jsonl
start=$(date +%s)
$T --prompts $P --out $O --save-text --resume -m $M -ngl 99 -ncmoe 12 -fa on -c 8192 -b 2048 -ub 512 -n 1536 2>$O/run.log
rc=$?
grep -e '^\[' $O/run.log | tail -50
echo "exit $rc after $(( $(date +%s) - start )) s; $(grep -c 'trace ok' $O/run.log) traced ok, $(grep -c 'TRACE BAD' $O/run.log) bad"
