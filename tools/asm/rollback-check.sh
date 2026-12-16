#!/bin/bash
# Builds and runs rollback-check.cpp against the patched tree. Stops the service for about five minutes.
#   TREE=~/src-master/m4 bash rollback-check.sh
set -uo pipefail
cd "$(dirname "$0")"; mkdir -p build
TREE=${TREE:-~/src-master/m4}; BIN=$TREE/build/bin; so=$PWD/build/libasmkernels.so
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I$TREE/common -I$TREE/include -I$TREE/ggml/include -I$TREE/vendor rollback-check.cpp -o build/rollback-check \
  -L$BIN -Wl,-rpath,$BIN -lllama-common -lllama -lggml -lggml-base || exit 1
curl -s -m 5 localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is answering someone; not now"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "rollback-check $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
LD_PRELOAD=$so build/rollback-check -m $M -f ~/src/llama.cpp/ggml/src/ggml-backend.cpp -ngl 99 -fa on -c 4096 -b 2048 -ub 256 -ctk q8_0 -ctv q8_0 \
  -ot per_layer_token_embd=CPU -cmoe 2>build/rollback-check.log
echo "exit $?"
