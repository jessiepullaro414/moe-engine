#!/bin/bash
# Dumps the scheduler's split listing (GGML_SCHED_DEBUG=2) for one generated token.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/dump-splits.sh [cache|ncmoe12] [extra args...]
set -uo pipefail
cfg=${1:-cache}; shift || true
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
O=/root/moe-engine/bench/splits; mkdir -p $O
P=/root/moe-engine/bench/prof/one-prompt.jsonl
case $cfg in
  cache)   args="-cmoe -lm none --moe-cache-mib 4854" ;;
  ncmoe12) args="-ncmoe 12" ;;
  *)       args="" ;;
esac
MOE_TRACE_GGML_LOG=1 GGML_SCHED_DEBUG=2 $T --prompts $P --out $O/run-$cfg --no-trace \
  -m $M -ngl 99 -fa on -c 4096 -n 3 $args "$@" > $O/$cfg.log 2>&1
echo "$cfg: $(grep -c '## SPLIT' $O/$cfg.log) split headers in $(wc -l < $O/$cfg.log) lines"
