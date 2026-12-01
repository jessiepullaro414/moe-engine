#!/bin/bash
# Loads a model with given args and prints the VRAM buffers, or the allocation error. Runs on the Linux PC.
#   bash probe-vram.sh MODEL.gguf [llama-server args...]
model=$1; shift
export LD_LIBRARY_PATH=~/.local/lib/ollama:~/.local/lib/ollama/cuda_v13
cd ~/.local/lib/ollama/cuda_v13
../llama-server -m "$model" --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 8192 -np 1 -lv 4 "$@" > /tmp/probe.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:8091/health > /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep 1; done
if curl -sf localhost:8091/health > /dev/null; then
  echo "OK: $* -> GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
else
  echo "FAILED: $*"
  grep -e 'cudaMalloc failed' -e 'failed to allocate' /tmp/probe.log | head -2 | sed 's/^[0-9.]* [A-Z] //'
fi
grep -e 'CUDA0 compute buffer' -e 'CUDA0 model buffer' -e 'MoE cache size' -e 'slots (' /tmp/probe.log | sed 's/^[0-9.]* [A-Z] /  /' | sort -u
kill -INT $pid 2> /dev/null; wait $pid 2> /dev/null
