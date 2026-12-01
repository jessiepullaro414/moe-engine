#!/bin/bash
# A 4-turn coding conversation (bench_multiturn_client.py) against one llama-server setup: the
# service's settings plus the given args (e.g. -ctxcp 4). Stops llama-inkling.service meanwhile;
# the page cache is not dropped (a running service's state), but one warm-up prompt runs first.
#   bash bench-multiturn.sh NAME [extra llama-server args...]
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=~/src/llama.cpp/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
port=8095
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
$bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c 8192 -np 1 -lv 4 \
  -b 2048 -ub 1024 --cache-ram 0 -ot "blk\.(6|7)\.$E=CUDA0" -cmoe "$@" > $B/mt-$name.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "=== $name: $*"
curl -s localhost:$port/completion -d '{"prompt": "int main() { return 0; }", "n_predict": 8}' > /dev/null
python3 $B/bench_multiturn_client.py $port ~/src/llama.cpp/ggml/src/ggml-backend.cpp $B/mt-$name.json 4
echo "  peak RSS $(grep VmHWM /proc/$pid/status | awk '{printf "%.2f GiB", $2/1048576}')"
grep -h -o 'created context checkpoint [0-9]* of [0-9]* (pos_min = [0-9]*, pos_max = [0-9]*, n_tokens = [0-9]*, size = [0-9.]* MiB)' $B/mt-$name.log | tail -3 | sed 's/^/  /'
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
[ $was_active = 1 ] && sudo systemctl start llama-inkling
