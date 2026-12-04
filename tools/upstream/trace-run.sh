#!/bin/bash
# One generation run of moe-trace (7 coding prompts x 512 greedy tokens) against one llama.cpp build.
#   bash trace-run.sh BINDIR NAME MODEL [llama.cpp args...]
# BINDIR holds libllama.so and a moe-trace-bin built against the same tree (see build-upstream.sh).
# Writes /root/moe-engine/bench/up/NAME.{log,summary} and prints the summary.
set -uo pipefail
bin=$1; name=$2; model=$3; shift 3
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/bench-prompts.jsonl
O=/root/moe-engine/bench/up; mkdir -p $O
rm -rf $O/$name
LD_LIBRARY_PATH=$bin $bin/moe-trace-bin --prompts $P --out $O/$name --no-trace --save-text -lv 4 -m $model "$@" > $O/$name.log 2>&1
python3 -I - "$O/$name" "$name" > $O/$name.summary <<'PY'
import json, glob, sys, hashlib
r = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/*.json")) if not f.endswith("summary.json")]
g = sum(x["n_gen"] for x in r); t = sum(x["ms_gen"] for x in r)
h = hashlib.sha256("".join(x["output_hash"] for x in r).encode()).hexdigest()[:12]
print(f"{sys.argv[2]}: {len(r)} prompts, {g} tokens, {1000*g/t:.1f} t/s, output hash {h}")
PY
cat $O/$name.summary
grep -h -e 'MoE cache size' -e 'slots (' -e 'share the slots' -e 'hit rate' -e 'uploaded' -e 'host experts' $O/$name.log | sed 's/^.*impl: /  /; s/^.*llama_moe_cache: /  /' | sort -u | head -8
