#!/bin/bash
# bias patch: gpt-oss-20b generation with the MoE cache, master vs up/moe-cache-bias, order A B B A per cache size.
#   bash bias-ab.sh      (binaries from build-upstream.sh in /root/moe-engine/up-bin/{base,moe-cache-bias})
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
for mib in 4045 4854 5663; do
  i=0
  for v in base moe-cache-bias moe-cache-bias base; do
    i=$((i+1))
    bash $H/trace-run.sh $U/$v bias-$mib-$i-$v $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -cmoe -lm none --moe-cache-mib $mib | head -1
    grep -h 'splits' /root/moe-engine/bench/up/bias-$mib-$i-$v.log | tail -1 | sed 's/^.*sched_reserve/  sched_reserve/'
  done
done
echo BIAS-AB-DONE
