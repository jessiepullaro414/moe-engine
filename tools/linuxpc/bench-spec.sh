#!/bin/bash
# Speculative decoding against the service's settings: runs bench_spec_client.py twice (the first
# pass warms the page cache and the prompts) on a server with the given extra args.
#   bash bench-spec.sh NAME [extra llama-server args...]     e.g. --spec-type ngram-simple
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=~/src/llama.cpp/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
port=8098
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c 32768 -np 1 -lv 4 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 6 -ot "blk\.(6)\.$E=CUDA0" -cmoe "$@" > $B/spec-$name.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $name: $*"
if curl -sf localhost:$port/health > /dev/null; then
  for pass in 1 2; do
    echo "  pass $pass"
    python3 $B/bench_spec_client.py $port ~/src/llama.cpp/ggml/src/ggml-backend.cpp $B/spec-$name-$pass.json
  done
else
  echo "  server did not start"; grep -i -E 'error|invalid|failed' $B/spec-$name.log | head -3
fi
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
[ $was_active = 1 ] && sudo systemctl start llama-inkling
