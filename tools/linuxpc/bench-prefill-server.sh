#!/bin/bash
# Prompt reading AND generation of one llama-server setup (our native build, IQ4_XS unless MODEL=):
# long coding prompts (bench_prefill_client.py), then the 7-prompt generation benchmark.
# Stops llama-inkling.service meanwhile; the page cache is dropped first.
#   bash bench-prefill-server.sh NAME [llama-server args...]
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
SRC=${SRC:-~/src/llama.cpp/ggml/src/ggml-backend.cpp}
SIZES=${SIZES:-1024,2048,4096,7000}
port=8092
reads() { awk '$3 == "nvme0n1" {print $6 * 512}' /proc/diskstats; }
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
$bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-8192} -np 1 -lv 4 \
  --cache-ram 0 -ctxcp 0 "$@" > $B/pfs-$name.log 2>&1 &
pid=$!
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $B/pfs-$name.vram &
nv=$!
for i in $(seq 1 300); do
  curl -sf localhost:$port/health > /dev/null && break
  kill -0 $pid 2> /dev/null || break
  sleep 1
done
echo "=== $name: $*"
if curl -sf localhost:$port/health > /dev/null; then
  r0=$(reads)
  python3 $B/bench_prefill_client.py $port $SRC $B/pfs-$name.json $SIZES 2
  echo "  prompt reading read $(( ($(reads) - r0) / 1000000 )) MB from the NVMe"
  # GENREPS=2: a warm-up pass of the generation benchmark, then the measured one (pfs-NAME-gen.json)
  for g in $(seq 1 ${GENREPS:-1}); do
    [ "${GEN:-1}" = 1 ] && python3 $B/bench_client.py $port $B/bench-prompts.jsonl $B/pfs-$name-gen.json 512 | grep TOTAL | sed "s/^/  pass $g:/"
  done
else
  echo "  server did not start"; grep -E 'failed|out of memory' $B/pfs-$name.log | head -3
fi
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
kill $nv 2>/dev/null
echo "  peak VRAM $(sort -n $B/pfs-$name.vram | tail -1) MiB"
[ $was_active = 1 ] && sudo systemctl start llama-inkling
