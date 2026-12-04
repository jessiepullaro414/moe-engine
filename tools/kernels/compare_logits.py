"""Compare logit-hash runs: python3 compare_logits.py DIR REF OTHER... (each a run folder in DIR).

Per prompt: generated tokens equal, every sampled position's logits hash equal, and where the first difference is."""
import json, glob, os, sys

d, ref, others = sys.argv[1], sys.argv[2], sys.argv[3:]

def load(run):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, run, "*.json"))):
        if f.endswith("summary.json"):
            continue
        r = json.load(open(f))
        out[r["id"]] = r
    return out

a = load(ref)
ok_all = len(a) > 0
if not a:
    print(f"no results in {ref}")
for o in others:
    b = load(o)
    n_tok = n_pos = n_same_pos = 0
    same_prompts = 0
    for pid, ra in a.items():
        rb = b.get(pid)
        if rb is None:
            print(f"  {o}: {pid} missing")
            ok_all = False
            continue
        ha, hb = ra["step_logit_hashes"], rb["step_logit_hashes"]
        same = ra["tokens"] == rb["tokens"] and ha == hb
        same_prompts += same
        n_tok += len(ra["tokens"])
        n_pos += len(ha)
        k = sum(1 for x, y in zip(ha, hb) if x == y)
        n_same_pos += k
        if not same:
            first = next((i for i, (x, y) in enumerate(zip(ha, hb)) if x != y), min(len(ha), len(hb)))
            print(f"  {o} vs {ref}: {pid} differs from sampled position {first} (tokens equal: {ra['tokens'] == rb['tokens']})")
    ok_all &= same_prompts == len(a)
    print(f"{o} vs {ref}: {same_prompts}/{len(a)} prompts identical, {n_same_pos}/{n_pos} logit rows bit-identical, "
          f"{n_tok} generated tokens compared")
print("ALL IDENTICAL" if ok_all else "DIFFERENCES FOUND")
