#!/bin/bash
# GPU kernels of a generated Qwen4 token, with Nsight Systems on the server itself (256 tokens, short prompt).
set -uo pipefail
B=~/moe-bench; BIN=${BIN:-~/src-master/m3/build/bin}; port=8095; n=$B/nsys-qwen4
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "gpu profile $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
rm -f $n.*
nsys profile -t cuda --cuda-graph-trace=node -o $n $BIN/llama-server -m $M --port $port --host 127.0.0.1 -ngl 99 -fa on \
  -c 8192 -np 1 -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 0 --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU -cmoe > $n.log 2>&1 &
for i in $(seq 1 120); do curl -sf -m 2 localhost:$port/health > /dev/null && break; sleep 1; done
curl -s localhost:$port/completion -H 'Content-Type: application/json' -d '{"prompt":"// A hash map in C++\n","n_predict":256,"temperature":0,"ignore_eos":true}' | grep -o '"predicted_per_second":[0-9.]*'
pkill -TERM -x llama-server; wait
[ -f $n.qdstrm ] && /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i $n.qdstrm > /dev/null 2>&1
nsys stats --report cuda_gpu_kern_sum --format csv $n.nsys-rep 2>/dev/null | python3 $B/nsys_summary.py kern 40
nsys stats --report cuda_api_sum --format csv $n.nsys-rep 2>/dev/null | python3 $B/nsys_summary.py api 8
