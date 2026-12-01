#!/bin/bash
# Runs one llama-server setup on the Linux PC and benchmarks it with the coding prompts.
#   bash run-inkling.sh NAME MODEL.gguf [llama-server args...]
# Uses the llama.cpp server that Ollama installed (~/.local/lib/ollama). Results: ~/moe-bench/NAME.*
set -uo pipefail
name=$1; model=$2; shift 2
B=~/moe-bench; mkdir -p $B
# SERVER=ollama (default): the llama-server Ollama ships; ggml finds its CUDA backend (libggml-cuda.so) in the
# current directory, so it runs from Ollama's CUDA 13 folder.
# SERVER=ours: our llama.cpp build in ~/moe-engine/llama (CUDA backend linked in), with Ollama's CUDA 13 runtime.
# SERVER=native: built on the laptop itself (build-native.sh).
if [ "${SERVER:-ollama}" = native ]; then
  # SERVER=native: built on this laptop by build-native.sh (its own CPU and GPU, CUDA 12.4)
  cd ~/src/llama.cpp/build/bin
  srv=./llama-server
elif [ "${SERVER:-ollama}" = ours ]; then
  export LD_LIBRARY_PATH=~/moe-engine/llama:~/.local/lib/ollama/cuda_v13
  cd ~/moe-engine/llama
  srv=./llama-server
else
  export LD_LIBRARY_PATH=~/.local/lib/ollama:~/.local/lib/ollama/cuda_v13
  cd ~/.local/lib/ollama/cuda_v13
  srv=../llama-server
fi
port=8090
# the page cache is not dropped between runs (that needs sudo): mmap runs see whatever earlier runs left in RAM
$srv -m "$model" --port $port --host 127.0.0.1 -ngl 99 -fa on -c 8192 -np 1 -lv 4 "$@" > $B/$name.log 2>&1 &
pid=$!
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $B/$name.vram &
nv=$!
for i in $(seq 1 600); do
  curl -sf localhost:$port/health > /dev/null && break
  kill -0 $pid 2> /dev/null || break
  sleep 1
done
if ! curl -sf localhost:$port/health > /dev/null; then
  echo "$name: server did not start"; tail -5 $B/$name.log; kill $nv 2> /dev/null; exit 1
fi
echo "=== $name: $* (loaded in $i s)"
python3 ~/moe-bench/bench_client.py $port ~/moe-bench/bench-prompts.jsonl $B/$name.json 512
rss=$(grep VmHWM /proc/$pid/status | awk '{print $2/1024/1024 " GiB"}')
kill -INT $pid; wait $pid 2> /dev/null
kill $nv 2> /dev/null
echo "  peak RSS $rss, peak VRAM $(sort -n $B/$name.vram | tail -1) MiB"
grep -h -e 'MoE cache size' -e 'slots (' -e 'ubatch <= 8' -e 'share the slots' -e 'sched_reserve: graph' -e 'exps.bias' $B/$name.log | sed 's/^.*\] //; s/^[0-9.]* [A-Z] //' | sort -u | head -10 | sed 's/^/  /'
