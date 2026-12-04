#!/bin/bash
# Do two llama.cpp builds compute the same thing? KL divergence of next-token distributions on the text of
# kld-check.sh (8 chunks of 1024 tokens of code, the second half of each scored), llama-perplexity, same model file.
# The reference is build A's CPU path (all experts on the CPU, --no-op-offload, -ub 512); each other run is
# compared with it. Controls give the noise floor: A's CPU path at -ub 256 (different batching only) and A's
# GPU path (op offload, -ub 512) against the CPU path. Then each build under test, CPU path and GPU path.
#   BUILDS="M0:~/src-master/plain/build/bin M3:~/src-master/m3/build/bin" bash kld-builds.sh
#   (build A is $A, default ~/src/llama.cpp/build/bin; a build whose GPU path does not fit gets GPUSKIP=name,name)
# Output: ~/moe-bench/kld-b-*.log and a summary on stdout. Stops the service meanwhile and starts it again.
set -uo pipefail
B=~/moe-bench; A=${A:-$HOME/src/llama.cpp/build/bin}
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
T=$B/kld-text.txt
cat ~/src/llama.cpp/src/llama-context.cpp ~/src/llama.cpp/convert_hf_to_gguf.py | head -c 400000 > $T
common="-m $M -f $T -c 1024 --chunks 8 -b 1024 -ngl 99 -fa on -cmoe"
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
run() { local name=$1 bin=$2; shift 2; echo "=== $name: $*"; $bin/llama-perplexity $common "$@" > $B/kld-b-$name.log 2>&1; echo "  exit $?"; }
names=(base A-control A-gpu)
run base      $A -ub 512 --no-op-offload --kl-divergence-base $B/kld-b-base.bin
run A-control $A -ub 256 --no-op-offload --kl-divergence-base $B/kld-b-base.bin --kl-divergence
run A-gpu     $A -ub 512                 --kl-divergence-base $B/kld-b-base.bin --kl-divergence
for spec in ${BUILDS:-}; do
  n=${spec%%:*}; bin=${spec#*:}; bin=${bin/#\~/$HOME}
  run $n-cpu $bin -ub 512 --no-op-offload --kl-divergence-base $B/kld-b-base.bin --kl-divergence; names+=($n-cpu)
  if [[ ",${GPUSKIP:-}," != *",$n,"* ]]; then
    run $n-gpu $bin -ub 512 --kl-divergence-base $B/kld-b-base.bin --kl-divergence; names+=($n-gpu)
  fi
done
[ $was_active = 1 ] && sudo systemctl start llama-inkling
for n in base "${names[@]:1}"; do
  echo "--- $n"
  grep -E 'Final estimate|Mean    KLD|Maximum KLD|99.9%   KLD|Same top p|Mean PPL\(Q\)|Mean PPL\(base\)|RMS Δp|prompt eval time' $B/kld-b-$n.log | sed 's/^/  /'
done
rm -f $B/kld-b-base.bin
