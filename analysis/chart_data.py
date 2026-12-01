"""Collects the numbers behind docs/charts.html into one JSON file.

python3 -I analysis/chart_data.py /root/moe-engine/traces/coding-v1 out.json
Per-layer expert use (generated tokens), the top-N coverage curve, and token-to-token reuse.
"""
import json, sys
from pathlib import Path
import numpy as np

TR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
L, E, K = 24, 32, 4
c = np.zeros((L, E))
same = tot = 0
n_tok = 0
for j in sorted(TR.glob("*.json")):
    m = json.loads(j.read_text())
    if not isinstance(m, dict) or not m.get("trace_ok"):
        continue
    d = np.load(TR / f"{m['id']}.ids.npy")[m["n_prompt"]:]
    n_tok += len(d)
    for l in range(L):
        c[l] += np.bincount(d[:, l].ravel(), minlength=E)[:E]
        a = d[:, l]
        prev = a[:-1]; cur = a[1:]
        same += sum(len(set(x) & set(y)) for x, y in zip(prev.tolist(), cur.tolist()))
        tot += K * len(cur)
share = c / c.sum(axis=1, keepdims=True)
srt = -np.sort(-share, axis=1)
cover = np.cumsum(srt, axis=1)
json.dump({
    "tokens": n_tok,
    "share": np.round(share, 5).tolist(),          # [layer][expert]
    "cover_mean": np.round(cover.mean(axis=0), 4).tolist(),
    "cover_min": np.round(cover.min(axis=0), 4).tolist(),
    "cover_max": np.round(cover.max(axis=0), 4).tolist(),
    "reuse": same / tot,
}, open(OUT, "w"))
print("tokens", n_tok, "reuse", round(same / tot, 4), "top16 mean", round(float(cover.mean(axis=0)[15]), 4))
