#!/bin/bash
# Starts llama-server (our native build) with the given args just long enough to read what it
# allocates (model, KV, compute buffers), then stops it. Stops llama-inkling.service meanwhile.
#   bash probe-buffers.sh [llama-server args...]      (IQ4_XS unless MODEL= is set)
set -uo pipefail
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
log=$(mktemp)
${BIN:-$HOME/src/llama.cpp/build/bin}/llama-server -m "$M" --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-8192} -np 1 -lv 4 "$@" > $log 2>&1 &
pid=$!
for i in $(seq 1 120); do
  grep -q -e 'listening on' -e 'failed to create' -e 'failed to load' -e 'failed to initialize' $log && break
  kill -0 $pid 2>/dev/null || break; sleep 1
done
vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)
# a background job of a script starts with SIGINT ignored, so stop it with SIGTERM, then SIGKILL
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
echo "=== $*"
grep -h -E 'model buffer size|KV buffer size|compute buffer size|output buffer|failed|out of memory|graph splits' $log \
  | sed 's/^[0-9.]* [A-Z] //' | grep -v CPU_Mapped | sort | uniq -c | sed 's/^ */  /'
echo "  VRAM used while up: $vram"
rm -f $log
[ $was_active = 1 ] && sudo systemctl start llama-inkling
