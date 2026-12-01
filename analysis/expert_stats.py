"""First look at expert traces from moe-trace (Phase 3 -> 4).

python3 -I analysis/expert_stats.py /root/moe-engine/traces/coding-v1 /root/moe-engine/models/gpt-oss-20b-MXFP4.gguf /root/moe-engine/engine

Prints, for generated tokens (decode, the phase a cache speeds up):
- expert sizes from the GGUF (measured, not estimated)
- how concentrated each layer's expert use is (entropy, share covered by the top N)
- temporal locality: chance an expert used for token t is used again for t+1
- hit rate per layer for an LRU cache and for a static "most used" profile, at
  equal VRAM to llama.cpp's --n-cpu-moe split
- the static profile learned on other task families vs on the family itself
Prefill is reported separately: a prompt touches nearly every expert.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

TR, GGUF, ENGINE = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(ENGINE / "gguf-py"))
from gguf import GGUFReader  # noqa: E402

SKIPPED = 254

# ---------------------------------------------------------------- expert sizes
rd = GGUFReader(GGUF)
per_layer = defaultdict(int)
n_expert = None
other = 0
for t in rd.tensors:
    if "_exps" in t.name:
        per_layer[int(t.name.split(".")[1])] += int(t.n_bytes)
        n_expert = int(t.shape[-1])
    else:
        other += int(t.n_bytes)
exp_bytes = per_layer[0] / n_expert
print(f"experts: {len(per_layer)} layers x {n_expert}, {exp_bytes / 2**20:.2f} MiB each "
      f"(gate+up+down incl. biases), {sum(per_layer.values()) / 2**30:.2f} GiB all experts; "
      f"everything else {other / 2**30:.2f} GiB")

# ---------------------------------------------------------------- load traces
runs = []
for j in sorted(TR.glob("*.json")):
    m = json.loads(j.read_text())
    if not isinstance(m, dict) or "id" not in m:   # summary / results files
        continue
    if not m.get("trace_ok"):
        print("skip (trace not ok):", m["id"]); continue
    ids = np.load(TR / f"{m['id']}.ids.npy")
    runs.append((m, ids[:m["n_prompt"]], ids[m["n_prompt"]:]))
L, K = runs[0][2].shape[1], runs[0][2].shape[2]
E = n_expert
dec = [d for _, _, d in runs]
fams = sorted({m["family"] for m, _, _ in runs})
n_dec = sum(len(d) for d in dec)
print(f"{len(runs)} prompts, {sum(m['n_prompt'] for m, _, _ in runs)} prompt tokens, {n_dec} generated tokens, "
      f"families {fams}")


def counts(arrs):
    c = np.zeros((L, E))
    for a in arrs:
        for l in range(L):
            v = a[:, l].ravel(); v = v[v != SKIPPED]
            c[l] += np.bincount(v, minlength=E)[:E]
    return c

# ---------------------------------------------------------------- concentration
c = counts(dec)
p = c / c.sum(axis=1, keepdims=True)
ent = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
srt = -np.sort(-p, axis=1)
print("\nDECODE: how concentrated is each layer's expert use (uniform = 5.00 bits, top-8 would cover 25%)")
print("layer  entropy  top4   top8   top16  unused")
for l in range(L):
    print(f"{l:5d}  {ent[l]:6.2f}  {srt[l,:4].sum():5.1%} {srt[l,:8].sum():5.1%} {srt[l,:16].sum():5.1%}  {int((c[l]==0).sum()):3d}")
print(f"mean   {ent.mean():6.2f}  {srt[:, :4].sum(1).mean():5.1%} {srt[:, :8].sum(1).mean():5.1%} {srt[:, :16].sum(1).mean():5.1%}")

pre = counts([pr for _, pr, _ in runs])
print(f"PREFILL: experts touched per layer over all prompts: mean {(pre > 0).sum(1).mean():.1f} of {E}; "
      f"per prompt mean {np.mean([(counts([pr]) > 0).sum(1).mean() for _, pr, _ in runs]):.1f}")

# ---------------------------------------------------------------- temporal locality
same = tot = 0
for d in dec:
    for l in range(L):
        a = d[:, l]
        for t in range(1, len(a)):
            same += len(set(a[t]) & set(a[t - 1])); tot += K
print(f"\nDECODE locality: {same / tot:.1%} of experts for token t were also used for t-1 "
      f"(random would be {K / E:.1%})")

# ---------------------------------------------------------------- cache hit rates
def lru_hits(seq_rows, cap):
    """seq_rows: list of k-tuples for one layer, in order. Per-layer LRU of `cap` experts."""
    from collections import OrderedDict
    c, h, n = OrderedDict(), 0, 0
    for row in seq_rows:
        for e in row:
            n += 1
            if e in c: h += 1; c.move_to_end(e)
            else:
                c[e] = 1
                if len(c) > cap: c.popitem(last=False)
    return h, n


def static_hits(prof, arrs, cap):
    top = np.argsort(-prof, axis=1)[:, :cap]
    h = n = 0
    for a in arrs:
        for l in range(L):
            h += np.isin(a[:, l], top[l]).sum(); n += a[:, l].size
    return h, n

caps = [4, 8, 12, 16, 20, 24]
print("\nDECODE hit rate if each layer keeps `cap` experts on the GPU (same cap in every layer)")
print("cap  VRAM for experts  LRU     static(all)  static(other families)")
for cap in caps:
    lh = ln = 0
    for d in dec:   # cache starts cold for each prompt: a pessimistic choice
        for l in range(L):
            h, n = lru_hits([tuple(r) for r in d[:, l]], cap); lh += h; ln += n
    sh, sn = static_hits(c, dec, cap)
    oh = on = 0
    for f in fams:
        inn = [d for (m, _, d) in runs if m["family"] == f]
        out = [d for (m, _, d) in runs if m["family"] != f]
        h, n = static_hits(counts(out), inn, cap); oh += h; on += n
    gib = cap * L * exp_bytes / 2**30
    print(f"{cap:3d}  {gib:6.2f} GiB         {lh/ln:6.1%}  {sh/sn:8.1%}     {oh/on:8.1%}")

for ncmoe in (10, 12, 14):
    on_gpu = L - ncmoe
    cap = on_gpu * E // L
    gib = on_gpu * E * exp_bytes / 2**30
    print(f"--n-cpu-moe {ncmoe}: {on_gpu} whole layers on GPU = {gib:.2f} GiB, {on_gpu / L:.1%} of expert uses on GPU; "
          f"same VRAM as cap {cap} per layer")
