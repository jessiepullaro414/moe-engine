#!/bin/bash
# GPU kernel times of generation on this PC (WSL, RTX 3070 Ti Laptop), with Nsight Systems: llama-bench generating N tokens
# with the laptop service's placement (experts on the CPU except layer 6), then the looped-layer kernels and the total per token.
#   bash profile-kernels.sh TREE NAME [N]       e.g. /root/moe-engine/engine-kernels-base base-1 64
# llama-bench runs one warm-up token before the N measured ones, so the per-token numbers divide by N + 1.
set -uo pipefail
tree=$1; name=$2; ntok=${3:-64}
H=$(dirname "$(readlink -f "$0")"); O=/root/moe-engine/bench/kernels; mkdir -p $O
M=${MODEL:-/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf}
PLACE=${PLACE:-'blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0;ffn_(gate_up|down)_exps\.(weight|scale)=CPU'}
rm -f $O/nsys-$name.nsys-rep $O/nsys-$name.sqlite
nsys profile -t cuda --cuda-graph-trace=node -o $O/nsys-$name \
  $tree/build-cuda/bin/llama-bench -m "$M" -ngl 99 -fa 1 -ot "$PLACE" -ctk q8_0 -ctv q8_0 -ub 1024 -t 8 \
  -p 0 -n $ntok -r 1 -o md > $O/nsys-$name.md 2> $O/nsys-$name.log
echo "=== $name: $tree, $ntok tokens (exit $?)"
grep -E '^\| inkling' $O/nsys-$name.md | awk -F'|' '{print "  llama-bench:" $(NF-1)}'
nsys stats --report cuda_gpu_kern_sum --format csv $O/nsys-$name.nsys-rep 2>/dev/null > $O/nsys-$name-kern.csv
python3 -I $H/kern_table.py $O/nsys-$name-kern.csv $((ntok + 1))
