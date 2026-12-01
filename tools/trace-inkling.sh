#!/bin/bash
# Expert routing of Inkling 2 Mini on the coding prompts that are NOT in the 7-prompt benchmark,
# for a hot-expert profile that is tested on different work. Dev laptop, Q2_K_XL.
# No --moe-cache-mib: with the MoE cache on, moe-trace's eval callback sees only layer 0 while
# generating (the other 47 come out "skipped"). A layer split keeps it fast on the 8 GB GPU instead.
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/root/Project/moe-engine/tools/trace-inkling.sh [check]
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/Inkling-2-Mini-UD-Q2_K_XL.gguf
B=/mnt/c/Users/root/Project/moe-engine/benchmarks
O=/root/moe-engine/traces/inkling-coding
args="-m $M -ngl 99 -fa on -c 8192 -ub 256 -ncmoe 10"
export LD_LIBRARY_PATH=/root/moe-engine/engine-bias/build-cuda/bin
if [ "${1:-}" = check ]; then
  rm -rf $O-check; mkdir -p $O-check
  head -1 $B/bench-prompts.jsonl > $O-check/p.jsonl
  $T --prompts $O-check/p.jsonl --out $O-check $args -n 32 2> $O-check/run.log
  grep '^\[' $O-check/run.log
  python3 -I -c "
import json, glob, numpy as np
f = glob.glob('$O-check/*.ids.npy')[0]; a = np.load(f); m = json.load(open(f.replace('.ids.npy', '.json')))
d = a[m['n_prompt']:]
print('decode rows', len(d), 'missing', int((d == 255).sum()), 'skipped', int((d == 254).sum()), 'layers seen', int((d < 254).any(axis=(0, 2)).sum()), 'of', d.shape[1])"
  exit 0
fi
mkdir -p $O
python3 -I - "$B/prompts.jsonl" "$B/bench-prompts.jsonl" "$O/profile-prompts.jsonl" <<'EOF'
import json, sys
bench = {json.loads(l)["id"] for l in open(sys.argv[2])}
rows = [l for l in open(sys.argv[1]) if json.loads(l)["id"] not in bench]
open(sys.argv[3], "w").writelines(rows)
print(len(rows), "profile prompts (benchmark prompts left out:", len(bench), ")")
EOF
start=$(date +%s)
$T --prompts $O/profile-prompts.jsonl --out $O --resume $args -n 512 2> $O/run.log
echo "exit $? after $(( $(date +%s) - start )) s; $(grep -c 'trace ok' $O/run.log) traced ok, $(grep -c 'TRACE BAD' $O/run.log) bad"
