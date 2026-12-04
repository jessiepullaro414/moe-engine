#!/bin/bash
# Prompt steps after generation, on a server with the service's settings (stops llama-inkling itself):
#   bash bench-churn.sh NAME          a ~850-token prompt read in full, then 1,500 generated tokens, 4 cycles
#   LONG=1 bash bench-churn.sh NAME   the same prompts after a 12k-token shared prefix (bench_longstep_client.py)
# CTX=40960 matches the service (default 32768). Stops llama-inkling.service meanwhile and starts it again.
# CACHE=MiB:share uses the MoE cache instead of looped layer 6 on the GPU; other env passes through
# (e.g. GGML_SCHED_NO_WEIGHT_PREFETCH=1). BIN= another build's bin directory, MODEL= another file,
# EXTRA="..." more llama-server arguments (e.g. EXTRA="-ctxcp 0"; later ones win).
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}; M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E="ffn_(gate_up|down)_exps\.(weight|scale)"
if [ -n "${CACHE:-}" ]; then place=(-cmoe --moe-cache-mib ${CACHE%%:*} --moe-cache-cpu-share ${CACHE##*:}); else place=(-ot "blk\.(6)\.$E=CUDA0" -cmoe); fi
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m $M --port 8100 --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-32768} -np 1 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 "${place[@]}" ${EXTRA:-} > $B/churn-$1.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:8100/health > /dev/null && break; sleep 1; done
echo "=== $1"
client=bench_churn_client.py; [ "${LONG:-0}" = 1 ] && client=bench_longstep_client.py
python3 $B/$client 8100 ~/src/llama.cpp/ggml/src/ggml-backend.cpp $B/churn-$1.json 4
kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
[ $was_active = 1 ] && sudo systemctl start llama-inkling
