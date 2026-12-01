#!/bin/bash
# Runs upstream's scripts/moe-cache-tune.py on this machine (fits upload / CPU costs, replays its own routing).
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/run-tune.sh
set -uo pipefail
E=/root/moe-engine/engine
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
cd /root/moe-engine
python3 -I $E/scripts/moe-cache-tune.py --out /root/moe-engine/bench/tune --markdown -- \
  $E/build-cuda/bin/llama-server -m $M -cmoe -lm none -ngl 99 -fa on -c 8192
