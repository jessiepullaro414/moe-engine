"""One prompt per family from prompts.jsonl, for engine benchmarks.
python3 -I benchmarks/pick_subset.py benchmarks/prompts.jsonl benchmarks/bench-prompts.jsonl
"""
import json, sys
seen, out = set(), []
for line in open(sys.argv[1]):
    p = json.loads(line)
    if p["family"] not in seen and not p["id"].startswith("check"):
        seen.add(p["family"]); out.append(p)
with open(sys.argv[2], "w") as f:
    for p in out:
        f.write(json.dumps(p) + "\n")
print(len(out), "prompts:", [p["id"] for p in out])
