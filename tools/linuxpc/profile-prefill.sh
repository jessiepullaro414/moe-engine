#!/bin/bash
# Where a prompt batch's time goes: the profiling build (~/src/llama.cpp-prof, sched_profile_patch.py)
# with GGML_SCHED_PROFILE=1, the service's settings unless args are given, two 4,096-token prompts.
#   bash profile-prefill.sh NAME [llama-server args...]
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=~/src/llama.cpp-prof/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
args=("$@"); [ ${#args[@]} -eq 0 ] && args=(-b 2048 -ub 1024 -ot "blk\.(6|7)\.$E=CUDA0" -cmoe)
port=8094
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_SCHED_PROFILE=1 $bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c 8192 -np 1 -lv 4 \
  --cache-ram 0 -ctxcp 0 "${args[@]}" > $B/prof-$name.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $name: ${args[*]}"
python3 $B/bench_prefill_client.py $port ~/src/llama.cpp/ggml/src/ggml-backend.cpp $B/prof-$name.json 4096 2
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
grep -o 'sched profile:.*' $B/prof-$name.log | tail -6 | sed 's/^/  /'
[ $was_active = 1 ] && sudo systemctl start llama-inkling
