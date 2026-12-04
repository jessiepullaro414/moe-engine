#!/bin/bash
# Generation speed at 30-38k tokens of context, on a server with the service's settings
# (looped layer 6 on the GPU, 40,960 context, -ctxcp 3). Stops llama-inkling.service meanwhile.
#   SRC=~/moe-bench/long-source.cpp [TARGET=34000] [RUNS=3] [BIN=other build] [EXTRA="more llama-server args"] bash bench-longgen.sh NAME
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}; M=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
E="ffn_(gate_up|down)_exps\.(weight|scale)"
port=8104
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-40960} -np 1 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 -ot "blk\.(6)\.$E=CUDA0" -cmoe ${EXTRA:-} > $B/longgen-$1.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $1"
python3 $B/bench_longgen_client.py $port ${SRC:-$B/long-source.cpp} $B/longgen-$1.json ${TARGET:-34000} ${RUNS:-3} 300
kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
[ $was_active = 1 ] && sudo systemctl start llama-inkling
