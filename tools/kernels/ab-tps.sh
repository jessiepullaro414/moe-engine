#!/bin/bash
# Generation speed, base against new, on fresh processes in the order A B B A (twice by default): llama-bench with the laptop
# service's placement, -n 128 at context depth 0 and REPS repetitions after llama-bench's own warm-up run; every sample kept.
#   bash ab-tps.sh [rounds] [depth]
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); R=/root/moe-engine; O=$R/bench/kernels/tps; mkdir -p $O
M=${MODEL:-$R/models/Inkling-2-Mini-UD-Q2_K_XL.gguf}
rounds=${1:-2}; depth=${2:-0}; reps=${REPS:-5}
PLACE='blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0;ffn_(gate_up|down)_exps\.(weight|scale)=CPU'
i=0
for r in $(seq 1 $rounds); do
  for v in base new new base; do
    i=$((i+1))
    tree=$R/engine-kernels; [ $v = base ] && tree=$R/engine-kernels-base
    $tree/build-cuda/bin/llama-bench -m $M -ngl 99 -fa 1 -ot "$PLACE" -ctk q8_0 -ctv q8_0 -ub 1024 -t 8 \
      -p 0 -n 128 -d $depth -r $reps -o json > $O/d$depth-$i-$v.json 2> $O/d$depth-$i-$v.log
    python3 -I -c "
import json,sys
r=json.load(open('$O/d$depth-$i-$v.json'))[0]
print('$i $v', ' '.join(f'{x:.2f}' for x in r['samples_ts']))"
  done
done | tee $O/d$depth-summary.txt
python3 -I - $O/d$depth-summary.txt <<'EOF'
import sys, statistics as st
s = {"base": [], "new": []}
for l in open(sys.argv[1]):
    p = l.split()
    s[p[1]] += [float(x) for x in p[2:]]
for k, v in s.items():
    print(f"{k}: n={len(v)} min {min(v):.2f} median {st.median(v):.2f} max {max(v):.2f} mean {st.mean(v):.2f} sd {st.stdev(v):.2f} t/s")
mb, mn = st.mean(s["base"]), st.mean(s["new"])
print(f"new/base mean: {mn / mb:.4f} ({1000 / mb - 1000 / mn:+.3f} ms/token saved)")
EOF
