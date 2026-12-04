#!/bin/bash
# For the target laptop: the kernel change of phase 17, before (A) against after (B), in the order A B B A.
#  - Nsight Systems kernel times of 64 generated tokens (needs kern_table.py next to this script)
#  - llama-bench generation speed, -n 128, REPS samples per process after llama-bench's own warm-up
# Stops the service if it runs and starts it again at the end, as tools/linuxpc/profile-kernels.sh does.
#   bash laptop-ab.sh BIN_A BIN_B [rounds]     e.g. ~/src/llama.cpp/build/bin ~/src-k/llama.cpp/build/bin 2
set -uo pipefail
A=$1; B=$2; rounds=${3:-2}; reps=${REPS:-5}
H=$(dirname "$(readlink -f "$0")"); O=${OUT:-~/moe-bench/phase17}; mkdir -p $O
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
PLACE=${PLACE:-'blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0;ffn_(gate_up|down)_exps\.(weight|scale)=CPU'}
args=(-m "$M" -ngl 99 -fa 1 -ot "$PLACE" -ctk q8_0 -ctv q8_0 -ub 1024 -t 8 -p 0)
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
i=0
for r in $(seq 1 $rounds); do
  for v in A B B A; do
    i=$((i+1)); bin=$A; [ $v = B ] && bin=$B
    rm -f $O/nsys-$i-$v.nsys-rep
    nsys profile -t cuda --cuda-graph-trace=node -o $O/nsys-$i-$v $bin/llama-bench "${args[@]}" -n 64 -r 1 -o md > /dev/null 2> $O/nsys-$i-$v.log
    # the distro nsys cannot find its own importer: convert the .qdstrm by hand
    [ -f $O/nsys-$i-$v.qdstrm ] && /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i $O/nsys-$i-$v.qdstrm > /dev/null 2>&1 && rm -f $O/nsys-$i-$v.qdstrm
    nsys stats --report cuda_gpu_kern_sum --format csv $O/nsys-$i-$v.nsys-rep 2>/dev/null > $O/nsys-$i-$v-kern.csv
    echo "$i $v kernels: $(python3 -I $H/kern_table.py $O/nsys-$i-$v-kern.csv 65 | grep '^TSV' | cut -f2-)"
  done
done | tee $O/kernels.txt
echo "columns: depth_mix us, loop_ctrl_down us, loop_ctrl_up us, the three ms/token, all kernels ms/token, q8_0 mat-vec us"
i=0
for r in $(seq 1 $rounds); do
  for v in A B B A; do
    i=$((i+1)); bin=$A; [ $v = B ] && bin=$B
    $bin/llama-bench "${args[@]}" -n 128 -r $reps -o json > $O/tps-$i-$v.json 2> $O/tps-$i-$v.log
    python3 -I -c "
import json
r = json.load(open('$O/tps-$i-$v.json'))[0]
print('$i $v', ' '.join(f'{x:.2f}' for x in r['samples_ts']))"
  done
done | tee $O/tps.txt
python3 -I - $O/tps.txt <<'EOF'
import sys, statistics as st
s = {"A": [], "B": []}
for l in open(sys.argv[1]):
    p = l.split()
    s[p[1]] += [float(x) for x in p[2:]]
for k, v in s.items():
    print(f"{k}: n={len(v)} min {min(v):.2f} median {st.median(v):.2f} max {max(v):.2f} mean {st.mean(v):.2f} sd {st.stdev(v):.2f} t/s")
ma, mb = st.mean(s["A"]), st.mean(s["B"])
print(f"B/A mean: {mb / ma:.4f} ({1000 / ma - 1000 / mb:+.3f} ms/token saved)")
EOF
[ $was_active = 1 ] && sudo systemctl start llama-inkling
exit 0
