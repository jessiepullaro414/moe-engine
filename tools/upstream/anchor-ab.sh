#!/bin/bash
# anchor checkpoint: two agent threads sharing a ~12.6k-token preamble (bench_threads_client.py), thread A for 8 turns before thread B,
# Q2_K_XL with the experts on the CPU, -ctxcp 6; master vs up/server-anchor-checkpoint, order A B B A.
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
B=/root/moe-engine/bench/up; mkdir -p $B
cat /root/moe-engine/engine-upstream-base/docs/build.md /root/moe-engine/engine-upstream-base/README.md > $B/preamble-source.md
i=0
for v in base server-anchor-checkpoint server-anchor-checkpoint base; do
  i=$((i+1))
  bash $H/server-run.sh $U/$v anchor-$i-$v $M python3 -I $H/bench_threads_client.py @PORT@ $B/preamble-source.md $B/anchor-$i-$v.json 8 -- \
    -ngl 99 -fa on -c 20480 -np 1 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -cmoe -ctxcp 6
  grep -h -o -E 'created context checkpoint [0-9]+ of [0-9]+ \(pos_min = [0-9]+|erasing[^(]*\(pos_min = [0-9]+, pos_max = [0-9]+, n_tokens = [0-9]+|restored context checkpoint[^)]*\)' $B/anchor-$i-$v.log | sed 's/^/  log: /' | tail -25
done
echo ANCHOR-AB-DONE
