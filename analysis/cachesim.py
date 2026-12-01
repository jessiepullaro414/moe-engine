"""Phase 4 expert-cache simulator.

python3 -I analysis/cachesim.py /root/moe-engine/traces/coding-v1 [--quick]

Replays the generated-token expert picks from moe-trace and asks, for a VRAM
budget (in whole experts, 12.64 MiB each for gpt-oss-20b), which experts would
be on the GPU under each policy, and what that costs in time per token.

Policies (all keyed by (layer, expert), budgets in experts):
  layer-split    llama.cpp --n-cpu-moe: whole layers on the GPU (the baseline)
  static-layer   the N most used experts of every layer (N = budget / 24)
  static-global  the `budget` most used (layer, expert) pairs anywhere
  lru, lfu, dlfu (decayed LFU), static+lru (static start, then LRU)
  oracle         Belady: evicts the expert used furthest in the future (upper bound)
Static profiles and LFU priors come from the OTHER families only: each family
is replayed as held-out work (leave-one-family-out), prompts in order, with the
cache kept warm across that family's prompts.

Misses: computed on the CPU for this token (as llama.cpp does for CPU layers).
Dynamic policies may admit a missed expert with a background copy: at most
`admit` copies per token (they overlap with compute), resident from the next token.

Time per token = base + H * hop + M * cpu_expert, where H = layers with >= 1 CPU
expert and M = experts computed on the CPU. base and (hop + 4 * cpu_expert) are
fitted to the measured --n-cpu-moe sweep; the hop/expert split is uncertain, so
two cost sets bracket it (see COSTS).
"""
import heapq, json, sys
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np

TR = Path(sys.argv[1])
QUICK = "--quick" in sys.argv
SKIPPED = 254
E, L, K = 32, 24, 4
EXPERT_MIB = 12.64
COPY_MS = 1.021            # measured: one expert, pinned host -> GPU (pcie-bench)

# Measured generation speed (docs/baseline.md): experts of N layers on the CPU.
SWEEP = {24: 16.19, 18: 20.10, 14: 24.25, 12: 27.94, 10: 33.60}
n = np.array(list(SWEEP)); ms = 1000 / np.array(list(SWEEP.values()))
slope, base = np.polyfit(n, ms, 1)  # ms per CPU layer (4 experts + hop), ms with none
COSTS = {   # (hop ms, cpu ms per expert); hop + 4 * cpu = slope
    # test-backend-ops perf, MUL_MAT_ID mxfp4 n_mats=32 n_used=4 m=k=2880 n=1 on the CPU:
    # 538.6 us per matrix, x3 (gate, up, down) / 4 experts = 0.404 ms per expert
    "measured": (slope - 4 * 0.404, 0.404),
    "hop-heavy": (slope - 4 * 0.33, 0.33),   # bound: cheaper experts, dearer hop
    "hop-light": (0.25, (slope - 0.25) / 4), # bound: llama.cpp's hop nearly free
}

# ------------------------------------------------------------------ load traces
runs = []
for j in sorted(TR.glob("*.json")):
    m = json.loads(j.read_text())
    if not isinstance(m, dict) or not m.get("trace_ok"):   # summary / results files, bad traces
        continue
    d = np.load(TR / f"{m['id']}.ids.npy")[m["n_prompt"]:]
    if QUICK:
        d = d[:300]
    runs.append((m, d))
fams = sorted({m["family"] for m, _ in runs})


def counts(arrs):
    c = np.zeros((L, E))
    for a in arrs:
        for l in range(L):
            c[l] += np.bincount(a[:, l].ravel(), minlength=E)[:E]
    return c


# ------------------------------------------------------------------ policies
class Static:
    dynamic = False
    def __init__(self, resident): self.res = set(resident)
    def hit(self, key, t): return key in self.res


class LRU:
    dynamic = True
    def __init__(self, cap, init=()):
        self.cap, self.c = cap, OrderedDict((k, None) for k in list(init)[:cap])
    def hit(self, key, t):
        if key in self.c:
            self.c.move_to_end(key); return True
        return False
    def admit(self, key, t):
        if key in self.c: return
        self.c[key] = None
        if len(self.c) > self.cap: self.c.popitem(last=False)


class LFU:
    """Frequency with optional exponential decay (half-life in tokens); prior counts from training."""
    dynamic = True
    def __init__(self, cap, prior, half_life=None):
        self.cap, self.hl = cap, half_life
        self.f = {k: float(v) for k, v in prior.items()}
        self.t0 = {k: 0 for k in self.f}
        self.res = set(sorted(self.f, key=lambda k: -self.f[k])[:cap])
    def _score(self, k, t):
        v = self.f.get(k, 0.0)
        if self.hl: v *= 0.5 ** ((t - self.t0.get(k, t)) / self.hl)
        return v
    def hit(self, key, t):
        self.f[key] = self._score(key, t) + 1; self.t0[key] = t
        return key in self.res
    def admit(self, key, t):
        if key in self.res: return
        if len(self.res) < self.cap: self.res.add(key); return
        victim = min(self.res, key=lambda k: self._score(k, t))
        if self._score(victim, t) < self._score(key, t):
            self.res.remove(victim); self.res.add(key)


def simulate(policy, seqs, admit_per_token):
    """seqs: list of decode arrays [T, L, K]. Returns per-token H, M and copies."""
    H, M, C = [], [], []
    t = 0
    for d in seqs:
        for row in d:
            h = m = 0
            missed = []
            for l in range(L):
                ml = 0
                for e in row[l]:
                    if e == SKIPPED: continue
                    key = (l, int(e))
                    if not policy.hit(key, t):
                        ml += 1; missed.append(key)
                if ml: h += 1; m += ml
            copies = 0
            if policy.dynamic:
                for key in missed[:admit_per_token]:
                    policy.admit(key, t); copies += 1
            H.append(h); M.append(m); C.append(copies)
            t += 1
    return np.array(H), np.array(M), np.array(C)


def oracle(seqs, cap):
    """Belady's MIN over the whole held-out sequence (demand admission, free copies): an upper bound."""
    keys = []
    for d in seqs:
        for row in d:
            keys.append([(l, int(e)) for l in range(L) for e in row[l] if e != SKIPPED])
    nxt_pos = {}
    nxt = [None] * len(keys)
    for t in range(len(keys) - 1, -1, -1):
        nxt[t] = [nxt_pos.get(k, 1 << 60) for k in keys[t]]
        for k in keys[t]: nxt_pos[k] = t
    res, heap = {}, []
    H, M = [], []
    for t, ks in enumerate(keys):
        h = defaultdict(int)
        for k, nx in zip(ks, nxt[t]):
            if k not in res:
                h[k[0]] += 1
            res[k] = nx
            heapq.heappush(heap, (-nx, k))
        while len(res) > cap:
            nx, k = heapq.heappop(heap)
            if res.get(k) == -nx:
                del res[k]
        H.append(len(h)); M.append(sum(h.values()))
    return np.array(H), np.array(M), np.zeros(len(H))


# ------------------------------------------------------------------ run
budgets = {f"= -ncmoe {nc}": (L - nc) * E for nc in (14, 12, 10)}
admit = 8
rows = []
for bname, cap in budgets.items():
    nc = L - cap // E
    agg = defaultdict(lambda: [[], [], []])
    for f in fams:
        test = [d for m, d in runs if m["family"] == f]
        train = counts([d for m, d in runs if m["family"] != f])
        order = sorted(((train[l, e], (l, e)) for l in range(L) for e in range(E)), reverse=True)
        top_layer = [(l, int(e)) for l in range(L) for e in np.argsort(-train[l])[:cap // L]]
        top_global = [k for _, k in order[:cap]]
        prior = {(l, e): train[l, e] / max(1, train.sum()) * 1000 for l in range(L) for e in range(E)}
        pols = {
            "layer-split": lambda: Static([(l, e) for l in range(nc, L) for e in range(E)]),
            "static-layer": lambda: Static(top_layer),
            "static-global": lambda: Static(top_global),
            "lru": lambda: LRU(cap),
            "static+lru": lambda: LRU(cap, init=top_global),
            "lfu": lambda: LFU(cap, prior),
            "dlfu": lambda: LFU(cap, prior, half_life=200),
        }
        for pname, mk in pols.items():
            r = simulate(mk(), test, admit)
            for i in range(3): agg[pname][i].append(r[i])
        r = oracle(test, cap)
        for i in range(3): agg["oracle"][i].append(r[i])
    for pname, (Hs, Ms, Cs) in agg.items():
        Hc, Mc, Cc = np.concatenate(Hs), np.concatenate(Ms), np.concatenate(Cs)
        uses = len(Mc) * L * K
        out = {"budget": bname, "gib": cap * EXPERT_MIB / 1024, "policy": pname,
               "gpu_share": 1 - Mc.sum() / uses, "cpu_layers": Hc.mean(), "cpu_experts": Mc.mean(),
               "copy_mib_per_token": Cc.mean() * EXPERT_MIB}
        for cname, (hop, ce) in COSTS.items():
            t = base + Hc * hop + Mc * ce
            # copies run beside compute; only the part beyond the token's own time stalls it
            t = np.maximum(t, Cc * COPY_MS)
            out[cname] = 1000 / t.mean()
        rows.append(out)

print(f"fit to the measured sweep: base {base:.2f} ms + {slope:.2f} ms per CPU layer "
      f"(residuals {np.round(ms - (base + slope * n), 2).tolist()} ms)")
for c, (hop, ce) in COSTS.items():
    print(f"cost set {c}: hop {hop:.2f} ms per CPU layer, {ce:.2f} ms per CPU expert")
print(f"{len(runs)} prompts, {sum(len(d) for _, d in runs)} generated tokens, held out by family; admit <= {admit} copies/token\n")
hdr = (f"{'budget':12} {'GiB':>5} {'policy':14} {'on GPU':>7} {'CPU layers':>10} {'CPU exp':>8} {'copy MiB':>9} "
       f"{'t/s measured':>13} {'hop-heavy':>10} {'hop-light':>10}")
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['budget']:12} {r['gib']:5.2f} {r['policy']:14} {r['gpu_share']:7.1%} {r['cpu_layers']:10.1f} "
          f"{r['cpu_experts']:8.1f} {r['copy_mib_per_token']:9.1f} {r['measured']:13.1f} {r['hop-heavy']:10.1f} {r['hop-light']:10.1f}")
(TR / "cachesim.json").write_text(json.dumps(rows, indent=1))
