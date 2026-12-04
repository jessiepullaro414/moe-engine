#!/bin/bash
# profile-kernels.sh for base and new in the order A B B A, ROUNDS times, then one table: us per launch of each kernel,
# the three kernels and all kernels per token, and the q8_0 mat-vec time per launch as the GPU clock reference.
#   bash profile-ab.sh [rounds] [tokens]
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); R=/root/moe-engine; O=$R/bench/kernels
rounds=${1:-2}; ntok=${2:-64}
out=$O/profile-ab.tsv
printf 'run\tbuild\tdepth_mix_us\tloop_ctrl_down_us\tloop_ctrl_up_us\tthree_ms_per_token\tall_kernels_ms_per_token\tq8_0_matvec_us\tllama_bench_tps\n' > $out
i=0
for r in $(seq 1 $rounds); do
  for v in base new new base; do
    i=$((i+1))
    tree=$R/engine-kernels; [ $v = base ] && tree=$R/engine-kernels-base
    res=$(bash $H/profile-kernels.sh $tree ab-$i-$v $ntok)
    tps=$(echo "$res" | grep 'llama-bench:' | grep -o '[0-9.]* ±' | grep -o '[0-9.]*')
    printf '%s\t%s\t%s\t%s\n' $i $v "$(echo "$res" | grep '^TSV' | cut -f2-)" "$tps" >> $out
    tail -1 $out
  done
done
column -t $out
