#!/bin/bash
# GPU kernels of generation, with Nsight Systems: llama-bench (our native build, the service's
# placement and KV type) generating 64 tokens at context depth D, then per-kernel and per-API sums.
#   bash profile-kernels.sh NAME DEPTH [llama-bench args...]
set -uo pipefail
name=$1; depth=$2; shift 2
B=~/moe-bench; bin=~/src/llama.cpp/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
PLACE=${PLACE:-'blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0;ffn_(gate_up|down)_exps\.(weight|scale)=CPU'}
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
rm -f $B/nsys-$name.nsys-rep $B/nsys-$name.sqlite
nsys profile -t cuda --cuda-graph-trace=node -o $B/nsys-$name \
  $bin/llama-bench -m "$M" -ngl 99 -fa 1 -ot "$PLACE" -ctk q8_0 -ctv q8_0 -ub 1024 -t 8 \
  -p 0 -n 64 -d $depth -r 1 -o md "$@" > $B/nsys-$name.md 2> $B/nsys-$name.log
echo "=== $name: depth $depth $* (exit $?)"
# the distro nsys cannot find its own importer: convert the .qdstrm by hand
[ -f $B/nsys-$name.qdstrm ] && /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i $B/nsys-$name.qdstrm > /dev/null 2>&1 && rm -f $B/nsys-$name.qdstrm
grep -E '^\| inkling' $B/nsys-$name.md | awk -F'|' '{print "  llama-bench:" $(NF-1)}'
nsys stats --report cuda_gpu_kern_sum --format csv $B/nsys-$name.nsys-rep 2>/dev/null | python3 $B/nsys_summary.py kern 16
nsys stats --report cuda_api_sum --format csv $B/nsys-$name.nsys-rep 2>/dev/null | python3 $B/nsys_summary.py api 8
[ $was_active = 1 ] && sudo systemctl start llama-inkling
