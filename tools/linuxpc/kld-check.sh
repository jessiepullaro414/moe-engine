#!/bin/bash
# Does GPU op offload change Inkling's output? KL divergence of the next-token distributions against
# the CPU path (the service's way of reading prompts), with llama-perplexity, on code.
#   bash kld-check.sh            -> ~/moe-bench/kld-*.log
# Reference: all experts on the CPU, --no-op-offload, -ub 512. Then:
#   control  - the same CPU path at -ub 256 (how much harmless arithmetic-order noise looks like)
#   gpu      - op offload (experts copied to the GPU and computed there), -ub 512
#   gpu-kvq8 - the same with an 8-bit KV cache (-ctk q8_0 -ctv q8_0), with KVQ8=1
# -ub stays at 512: llama-perplexity needs logits for every token, 0.76 MiB each on the GPU.
set -uo pipefail
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
T=$B/kld-text.txt
# 8 chunks of 1024 tokens of code (C++ and Python from the llama.cpp tree), the second half of each scored
cat ~/src/llama.cpp/src/llama-context.cpp ~/src/llama.cpp/convert_hf_to_gguf.py | head -c 400000 > $T
common="-m $M -f $T -c 1024 --chunks 8 -b 1024 -ngl 99 -fa on -cmoe"
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
run() { local name=$1; shift; echo "=== $name: $*"; $bin/llama-perplexity $common "$@" > $B/kld-$name.log 2>&1; echo "  exit $?"; }
run base    -ub 512 --no-op-offload --kl-divergence-base $B/kld-base.bin
run control -ub 256 --no-op-offload --kl-divergence-base $B/kld-base.bin --kl-divergence
run gpu     -ub 512                 --kl-divergence-base $B/kld-base.bin --kl-divergence
[ "${KVQ8:-0}" = 1 ] && run gpu-kvq8 -ub 512 -ctk q8_0 -ctv q8_0 --kl-divergence-base $B/kld-base.bin --kl-divergence
[ $was_active = 1 ] && sudo systemctl start llama-inkling
for n in base control gpu $([ "${KVQ8:-0}" = 1 ] && echo gpu-kvq8); do
  echo "--- $n"
  grep -E 'Final estimate|Mean    KLD|Maximum KLD|99.9%   KLD|Same top p|Mean PPL\(Q\)|Mean PPL\(base\)|RMS Δp|prompt eval time' $B/kld-$n.log | sed 's/^/  /'
done
rm -f $B/kld-base.bin
