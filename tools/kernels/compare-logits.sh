#!/bin/bash
# Bit-for-bit check of a kernel change on the real model: the same greedy generation (7 coding prompts, 512 tokens each,
# chat template, the laptop service's placement, q8_0 KV, -ub 1024) with each build, the logits of every sampled position
# hashed (logit-hash), then compared. Runs in the order base, new, base, so base against base shows the runs are repeatable.
#   bash compare-logits.sh [n_predict]
# Env: BASE_TREE, NEW_TREE (llama.cpp trees, logit-hash built in <tree>/build-lh), MODEL, PROMPTS, OUT.
# On the laptop, for example:
#   for t in ~/src/llama.cpp ~/src-k/llama.cpp; do
#     cmake -S ~/src/moe-engine/tools/kernels/logit-hash -B $t/build-lh -G Ninja -DENGINE=$t -DENGINE_BUILD=$t/build && cmake --build $t/build-lh
#   done
#   BASE_TREE=~/src/llama.cpp NEW_TREE=~/src-k/llama.cpp MODEL=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf \
#     PROMPTS=~/src/moe-engine/benchmarks/bench-prompts.jsonl OUT=~/moe-bench/phase17/logits bash compare-logits.sh
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); R=/root/moe-engine
BASE_TREE=${BASE_TREE:-$R/engine-kernels-base}; NEW_TREE=${NEW_TREE:-$R/engine-kernels}
O=${OUT:-$R/bench/kernels/logits}; mkdir -p $O
M=${MODEL:-$R/models/Inkling-2-Mini-UD-Q2_K_XL.gguf}
P=${PROMPTS:-/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl}
N=${1:-512}
# BASE_LH, NEW_LH: where logit-hash was built, when it is not <tree>/build-lh (for a tree that must stay untouched)
BASE_LH=${BASE_LH:-$BASE_TREE/build-lh}; NEW_LH=${NEW_LH:-$NEW_TREE/build-lh}
# the common argument parser separates -ot entries with commas (llama-bench takes semicolons)
PLACE='blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0,ffn_(gate_up|down)_exps\.(weight|scale)=CPU'
run() {  # name, tree
  rm -rf $O/$1
  ${3:-$2/build-lh}/logit-hash --prompts $P --out $O/$1 -m $M -ngl 99 -fa on -ot "$PLACE" -ctk q8_0 -ctv q8_0 -c 8192 -b 2048 -ub 1024 \
    -t 8 -n $N > $O/$1.log 2>&1
  echo "== $1 ($2): exit $?"
  grep -E 't/s, tokens' $O/$1.log | sed 's/^/  /'
}
run base-1 $BASE_TREE $BASE_LH
run new-1  $NEW_TREE $NEW_LH
run base-2 $BASE_TREE $BASE_LH
python3 -I $H/compare_logits.py $O base-1 base-2 new-1
