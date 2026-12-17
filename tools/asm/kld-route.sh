#!/bin/bash
# Does it matter to the predictions where a prompt's experts are computed? KL divergence of the next-token
# distributions on 8 x 1024 tokens of code (the second half of each scored). Reference: the experts on the CPU, one
# token at a time with llama.cpp's own kernels, which is how every generated token is computed. Compared with it:
#   control  the same at another batch size, so rounding only
#   gpu      the experts copied to the GPU (the server's default for prompts)
#   cpu      --no-op-offload with our kernels and llama.cpp's 16-token tiles
#   BIN=~/src-master/m5/build/bin bash kld-route.sh
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so; BIN=${BIN:-~/src-master/m5/build/bin}; L=/tmp/kld-route; mkdir -p $L
M=${MODEL:-$(ls ~/models/qwen4-35b-a3b/*00001*.gguf)}
curl -s localhost:8080/slots | grep -q '"is_processing":true' && { echo "the service is busy"; exit 1; }
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock $L/base.bin' EXIT
echo "kld-route $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
head -c 400000 ~/moe-bench/long-source.cpp > $L/text
run() { local n=$1; shift; env "${E[@]}" $BIN/llama-perplexity -m $M -f $L/text -c 1024 --chunks 8 -b 1024 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -cmoe --kl-divergence-base $L/base.bin "$@" > $L/$n.log 2>&1
  echo "--- $n (exit $?)"; grep -E 'Final estimate|Mean    KLD|Median  KLD|99.0%   KLD|Maximum KLD|Same top p|Mean PPL' $L/$n.log | sed 's/^/  /'; }
E=(GGML_CPU_TILED_MM=0);  run reference -ub 256 --no-op-offload
E=(GGML_CPU_TILED_MM=0);  run control   -ub 128 --no-op-offload --kl-divergence
E=(GGML_CPU_TILED_MM=0);  run gpu       -ub 256 --kl-divergence
E=(LD_PRELOAD=$so);       run cpu       -ub 256 --no-op-offload --kl-divergence
