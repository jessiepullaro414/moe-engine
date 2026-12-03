#!/bin/bash
# How close is each Inkling file to the original weights? KL divergence of next-token distributions on
# code against UD-Q8_K_XL (the original release: NVFP4 experts byte-identical, everything else BF16),
# all on the CPU (-ngl 0, the reference's BF16 weights don't fit on a 4 GB card) with the same batches,
# so the files are the only difference. A control (the reference at another batch size) gives the
# arithmetic noise floor. Stops llama-inkling.service meanwhile.
#   bash kld-variants.sh FILE...        (paths relative to ~/models/inkling-2-mini)
set -uo pipefail
B=~/moe-bench; bin=~/src/llama.cpp/build/bin; D=~/models/inkling-2-mini
REF=$D/Inkling-2-Mini-UD-Q8_K_XL.gguf
T=$B/kld-text.txt
cat ~/src/llama.cpp/src/llama-context.cpp ~/src/llama.cpp/convert_hf_to_gguf.py | head -c 400000 > $T
common="-f $T -c 1024 --chunks ${CHUNKS:-8} -b 1024 -ngl 0 -t 8"
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
run() { local name=$1 model=$2; shift 2; local t0=$(date +%s)
  $bin/llama-perplexity -m $model $common "$@" > $B/kldv-$name.log 2>&1
  echo "=== $name ($(basename $model)): exit $?, $(( $(date +%s) - t0 )) s"; }
run reference $REF -ub 512 --kl-divergence-base $B/kldv-base.bin
run control   $REF -ub 256 --kl-divergence-base $B/kldv-base.bin --kl-divergence
for f in "$@"; do run "$(basename $f .gguf)" $D/$f -ub 512 --kl-divergence-base $B/kldv-base.bin --kl-divergence; done
[ $was_active = 1 ] && sudo systemctl start llama-inkling
for n in reference control "$@"; do
  n=$(basename $n .gguf); echo "--- $n"
  grep -E 'Final estimate|Mean    KLD|99.9%   KLD|Same top p|Mean PPL\(Q\)  ' $B/kldv-$n.log | sed 's/^/  /'
done
rm -f $B/kldv-base.bin
