#!/bin/bash
# Prompt-reading (prefill) speed of Inkling 2 Mini on the target laptop with llama-bench, plus how
# much each setup read from the NVMe. Stops llama-inkling.service while it runs (it holds the GPU)
# and starts it again afterwards.
#   bash bench-prefill.sh NAME [llama-bench args...]
# Defaults: IQ4_XS, our native build, the service's placement (looped layers 6-8 on the GPU, the
# other experts on the CPU, memory-mapped), -fa 1. Extra args come after and can override.
set -uo pipefail
name=$1; shift
B=~/moe-bench; bin=~/src/llama.cpp/build/bin
M=${MODEL:-~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf}
PLACE=${PLACE:-'blk\.(6|7|8)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0;ffn_(gate_up|down)_exps\.(weight|scale)=CPU'}
dev=nvme0n1   # the model sits on LUKS + LVM on this drive; count reads at the drive
reads() { awk -v d="$dev" '$3 == d {print $6 * 512}' /proc/diskstats; }
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
r0=$(reads); t0=$(date +%s)
$bin/llama-bench -m "$M" -ngl 99 -fa 1 -ot "$PLACE" -o md "$@" > $B/prefill-$name.md 2> $B/prefill-$name.log
rc=$?
r1=$(reads); t1=$(date +%s)
[ $was_active = 1 ] && sudo systemctl start llama-inkling
echo "=== $name: $* (exit $rc, $((t1 - t0)) s, NVMe read $(( (r1 - r0) / 1000000 )) MB)"
grep -E '^\|' $B/prefill-$name.md | sed 's/^/  /'
[ $rc = 0 ] || tail -5 $B/prefill-$name.log
