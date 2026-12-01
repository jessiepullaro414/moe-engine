"""Hot-expert profile of Inkling 2 Mini from moe-trace traces, for tools/linuxpc/moe-pin.

python3 -I analysis/inkling_profile.py TRACES_DIR OUT_PROFILE.txt [MiB per stored layer, comma separated]

Counts generated-token expert uses per (stored layer, expert): the loop passes (trace layers 24-47)
are folded onto stored layers 6-17, as llama.cpp's inkling2_loop maps them. Prints how much of the
use the hottest experts cover for several lock budgets, using the target file's expert sizes.
"""
import json, sys
from pathlib import Path
import numpy as np

TR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
# IQ4_XS expert MiB per stored layer (tools/linuxpc/gguf_experts.py on the target file)
mib = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [547] * 20 + [668, 668, 587, 526]
N_PHYS, LOOP_START, LOOP_END, N_EXP = 24, 6, 18, 128
phys = lambda il: il if il < N_PHYS else LOOP_START + (il - N_PHYS) % (LOOP_END - LOOP_START)

counts = np.zeros((N_PHYS, N_EXP))
tokens = 0
for j in sorted(TR.glob("*.json")):
    m = json.loads(j.read_text())
    if not isinstance(m, dict) or not m.get("trace_ok"):
        continue
    d = np.load(TR / f"{m['id']}.ids.npy")[m["n_prompt"]:]
    tokens += len(d)
    for il in range(d.shape[1]):
        v = d[:, il].ravel()
        v = v[v < N_EXP]
        counts[phys(il)] += np.bincount(v, minlength=N_EXP)[:N_EXP]

rows = sorted(((counts[l, e], l, e) for l in range(N_PHYS) for e in range(N_EXP)), reverse=True)
with OUT.open("w") as f:
    for c, l, e in rows:
        f.write(f"{l} {e} {int(c)}\n")

total = counts.sum()
print(f"{tokens} generated tokens, {int(total)} expert uses (48 layer runs x 8 per token)")
print(f"experts never used while generating: {int((counts == 0).sum())} of {N_PHYS * N_EXP}")
print("lock budget  experts  share of generation's expert uses")
for gib in (2, 4, 6, 7, 8, 10):
    left, used, n = gib * 1024.0, 0.0, 0
    for c, l, e in rows:
        size = mib[l] / N_EXP
        if size <= left:
            left -= size; used += c; n += 1
    print(f"{gib:6d} GiB  {n:7d}  {100 * used / total:5.1f}%")
print(f"all experts: {sum(mib) / 1024:.2f} GiB")
