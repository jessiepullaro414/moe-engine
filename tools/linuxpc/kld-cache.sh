#!/bin/bash
# Does the MoE cache (hits computed on the GPU, misses on the CPU) change Inkling's output? KL divergence
# against the service's old placement (looped layer 6 on the GPU), with llama-perplexity in batches of
# 8 tokens, the size at which the cache is used (generation). The control is the old placement at -ub 4.
#   bash kld-cache.sh [cache MiB, default 547] [cpu share, default 0.99]
set -uo pipefail
B=~/moe-bench; bin=~/src/llama.cpp/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
E='ffn_(gate_up|down)_exps\.(weight|scale)'
mib=${1:-547}; share=${2:-0.99}
T=$B/kld-text.txt
cat ~/src/llama.cpp/src/llama-context.cpp ~/src/llama.cpp/convert_hf_to_gguf.py | head -c 400000 > $T
common="-m $M -f $T -c 512 --chunks ${CHUNKS:-6} -b 512 -ngl 99 -fa on -ctk q8_0 -ctv q8_0"
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
run() { local name=$1; shift; local t0=$(date +%s); $bin/llama-perplexity $common "$@" > $B/kldc-$name.log 2>&1; echo "=== $name: exit $?, $(( $(date +%s) - t0 )) s"; }
run base    -ub 8 -ot "blk\.(6)\.$E=CUDA0" -cmoe --kl-divergence-base $B/kldc-base.bin
run control -ub 4 -ot "blk\.(6)\.$E=CUDA0" -cmoe --kl-divergence-base $B/kldc-base.bin --kl-divergence
run cache   -ub 8 -cmoe --moe-cache-mib $mib --moe-cache-cpu-share $share --kl-divergence-base $B/kldc-base.bin --kl-divergence
[ $was_active = 1 ] && sudo systemctl start llama-inkling
for n in base control cache; do
  echo "--- $n"
  grep -E 'Final estimate|Mean    KLD|99.9%   KLD|Same top p|Mean PPL\(Q\)  |llama_moe_cache: ubatch' $B/kldc-$n.log | sed 's/^[0-9.]* [A-Z] //; s/^/  /'
done
rm -f $B/kldc-base.bin
