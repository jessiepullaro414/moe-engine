#!/bin/bash
# The engine's kernels against ours in the real server: unmodified build, ours swapped in with LD_PRELOAD.
# Service settings, 7 coding prompts of 512 tokens, two passes (the second is the number), order A B B A.
# Stops whichever LLM service is running and starts it again at the end, also after a failure.
#   bash ab-server.sh
set -uo pipefail
cd "$(dirname "$0")"
so=$PWD/build/libasmkernels.so
was=$(for s in llama-qwen4 llama-inkling; do systemctl is-active -q $s && echo $s; done)
trap '[ -n "$was" ] && sudo systemctl start $was; rm -f ~/moe-bench/agent.lock' EXIT
echo "asm A/B $(date)" > ~/moe-bench/agent.lock
[ -n "$was" ] && sudo systemctl stop $was
export BIN=${BIN:-~/src-master/m3/build/bin} CTX=${CTX:-81920}
flags=(-b 2048 -ub 256 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3)
run() {   # NAME PRELOAD
  LD_PRELOAD=$2 bash ~/moe-bench/bench-qwen4.sh "$1" "${flags[@]}" | grep -E "^===|TOTAL|faults|did not start"
  grep -h "asm kernels" ~/moe-bench/qwen4/$1.log | sort -u | sed 's/^/  /'
}
run asm-engine-1 ""
run asm-ours-1 "$so"
run asm-ours-2 "$so"
run asm-engine-2 ""
python3 - <<'PY'
import json, os
B = os.path.expanduser("~/moe-bench/qwen4/")
d = {n: json.load(open(f"{B}asm-{n}.p2.json")) for n in ("engine-1", "ours-1", "ours-2", "engine-2")}
for n, r in d.items(): print(f"{n:10} {r['gen_tps']:.2f} t/s")
sha = [[r["text_sha"] for r in x["rows"]] for x in d.values()]
print("answers identical in all four runs:", sum(len(set(c)) == 1 for c in zip(*sha)), "of", len(sha[0]))
PY
