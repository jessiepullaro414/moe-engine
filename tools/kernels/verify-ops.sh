#!/bin/bash
# Op-level checks of the kernel change, base build against new build:
#  1. test-backend-ops (CUDA against the CPU, its own tolerance) for DEPTH_MIX and LOOP_CTRL, each build
#  2. op-hash: the output bytes of the fused graphs on the GPU, each build, compared case by case (must be equal), and once
#     with GGML_CUDA_DISABLE_FUSION=1 to show that the hashes come from the fused kernels
# (test-backend-ops perf has no cases for these two ops; their times come from profile-kernels.sh)
#   bash verify-ops.sh
set -uo pipefail
R=/root/moe-engine; O=$R/bench/kernels/ops; mkdir -p $O
for v in base new; do
  tree=$R/engine-kernels; [ $v = base ] && tree=$R/engine-kernels-base
  for op in DEPTH_MIX LOOP_CTRL; do
    $tree/build-cuda/bin/test-backend-ops test -b CUDA0 -o $op > $O/tbo-$v-$op.txt 2>&1
    echo "test-backend-ops $v $op: $(grep -c 'OK' $O/tbo-$v-$op.txt) OK, $(grep -c 'FAIL' $O/tbo-$v-$op.txt) FAIL; $(grep -E 'tests passed|Backend CUDA0' $O/tbo-$v-$op.txt | tail -1)"
  done
  $tree/build-oh/op-hash 3 > $O/ophash-$v.txt 2> $O/ophash-$v.err; echo "op-hash $v: exit $?, $(wc -l < $O/ophash-$v.txt) cases"
done
GGML_CUDA_DISABLE_FUSION=1 $R/engine-kernels-base/build-oh/op-hash 1 > $O/ophash-unfused.txt 2> /dev/null
echo "op-hash base vs new: $(paste $O/ophash-base.txt $O/ophash-new.txt | awk '{ if ($2 == $4) s++; else d++ } END { print s+0 " equal, " d+0 " different" }')"
echo "op-hash base vs unfused (expected to differ where fused): $(paste $O/ophash-base.txt $O/ophash-unfused.txt | awk '{ if ($2 == $4) s++; else d++ } END { print s+0 " equal, " d+0 " different" }')"
diff <(awk '{print $1, $2}' $O/ophash-base.txt) <(awk '{print $1, $2}' $O/ophash-new.txt) && echo "op-hash: ALL EQUAL"
