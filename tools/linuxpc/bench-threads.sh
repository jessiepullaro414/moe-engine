#!/bin/bash
# Two agent threads sharing a ~12k-token preamble (bench_threads_client.py) against one llama-server
# setup: the service's settings (32k context, or CTX=40960 as the service runs, q8_0 KV, looped layer 6 on the GPU) plus the given args.
# Stops llama-inkling.service meanwhile.
#   bash bench-threads.sh NAME [extra llama-server args...]     e.g. -ctxcp 6, --cache-ram 1536
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
port=8096
# CACHE=MiB:share uses the MoE cache (hot experts on the GPU, misses on the CPU) instead of looped layer 6 on the GPU
if [ -n "${CACHE:-}" ]; then place=(-cmoe --moe-cache-mib ${CACHE%%:*} --moe-cache-cpu-share ${CACHE##*:}); else place=(-ot "blk\.(6)\.$E=CUDA0" -cmoe); fi
cat ~/src/llama.cpp/docs/build.md ~/src/llama.cpp/README.md > $B/preamble-source.md
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_SCHED_PROFILE=${PROFILE:-} GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-32768} -np 1 -lv 4 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 "${place[@]}" "$@" > $B/thr-$name.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $name: ${place[*]} $*"
r0=$(awk '$3 == "nvme0n1" {print $6 * 512}' /proc/diskstats)
python3 $B/bench_threads_client.py $port $B/preamble-source.md $B/thr-$name.json ${ATURNS:-2}
echo "  NVMe read $(( ($(awk '$3 == "nvme0n1" {print $6 * 512}' /proc/diskstats) - r0) / 1000000 )) MB"
echo "  peak RSS $(grep VmHWM /proc/$pid/status | awk '{printf "%.2f GiB", $2/1048576}')"
grep -h -o -E 'created context checkpoint [0-9]+ of [0-9]+ \(pos_min = [0-9]+|restored context checkpoint[^)]*\)|prompt cache: [^,]*|cache state: [0-9]+ prompts, [0-9.]+ MiB' $B/thr-$name.log | sort | uniq -c | sort -rn | head -6 | sed 's/^/  /'
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
[ $was_active = 1 ] && sudo systemctl start llama-inkling
