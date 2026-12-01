"""Summarises GGML_SCHED_DEBUG=2 output (tools/dump-splits.sh) for the last graph in the log.

python3 -I analysis/splits_summary.py /root/moe-engine/bench/splits/cache.log [layer]
Prints each split that touches the given layer: its backend, its inputs, and its nodes.
"""
import re, sys

lines = open(sys.argv[1], errors="replace").read().split("\n")
layer = sys.argv[2] if len(sys.argv) > 2 else "5"
starts = [i for i, l in enumerate(lines) if l.startswith("## SPLIT #0:")]
graph = lines[starts[-1]:]
splits = []
for l in graph:
    if l.startswith("## SPLIT"):
        m = re.match(r"## SPLIT #(\d+): (\S+) # (\d+) inputs:? ?(.*)", l)
        splits.append({"n": int(m.group(1)), "backend": m.group(2), "inputs": re.findall(r"\[(\S+) \(", m.group(4)), "nodes": []})
    elif l.startswith("node #") and splits:
        m = re.match(r"node #\s*\d+ \(\s*([^)]*)\):\s+(\S+)", l)
        if m:
            splits[-1]["nodes"].append(f"{m.group(2)} [{m.group(1).strip()}]")
print(f"{len(splits)} splits in the last graph")
suffix = f"-{layer}"
show = [s for s in splits if any(n.split(" ")[0].endswith(suffix) for n in s["nodes"]) or any(i.endswith(suffix) for i in s["inputs"])]
for s in show:
    print(f"\n#{s['n']} {s['backend']}  inputs: {', '.join(s['inputs']) or '-'}")
    for n in s["nodes"]:
        print("    " + n)
