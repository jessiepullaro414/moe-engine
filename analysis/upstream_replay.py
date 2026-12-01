"""Calibrated replay of llama.cpp's own MoE cache, and next-layer prefetch on top of it.

python3 -I analysis/upstream_replay.py /root/moe-engine/engine /root/moe-engine/bench/tune \
    /root/moe-engine/bench/moe-cache-trace /root/moe-engine/traces/coding-v1

Uses upstream's scripts/moe-cache-tune.py as a library: its trace reader, its copy of the
cache policy (ClassLRU), its replay and its time model, fitted by its own runs on this machine.

1. Fit: the time model from the tuning runs (prose, as upstream runs it).
2. Calibrate: replay the routing recorded on our coding prompts at the cache sizes we ran,
   predict t/s with the fitted model, compare with what we measured.
3. Prefetch: replay our 48 coding traces (decode tokens) through ClassLRU, with and without a
   next-layer prefetch: while layer l runs, upload the experts that usually follow its
   selection in layer l+1 (table learned on the other task families only).
   Prefetch uploads are charged at alpha x the demand upload cost: alpha 0 = fully hidden
   behind compute, alpha 1 = no better than a demand upload.
"""
import glob, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np

ENGINE, TUNE, CODING, TRACES = (Path(a) for a in sys.argv[1:5])
spec = importlib.util.spec_from_file_location("tune", ENGINE / "scripts" / "moe-cache-tune.py")
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)
SKIPPED = 254

# ------------------------------------------------------------------ 1. fit, as tune() does
runs = [json.load(open(p)) for p in sorted(glob.glob(str(TUNE / "run-*.json")))]
rtrace = tune.concat_traces([str(TUNE / f"run-{r['mib']}-{r['share']:g}.trace") for r in runs])
groups = rtrace[2]
gib = sum(g.expert_bytes * len(g.layers) for g in groups) / sum(len(g.layers) for g in groups) / 2**30
for r in runs:
    r["up_gib"], r["cpu_gib"] = r["up_mib"] / 1024 / r["tokens"], r["cpu"] * gib / r["tokens"]
m, errs, ok = tune.fit(runs)
print(f"time model (upstream fit on its {len(runs)} runs): base {m['base']:.2f} ms, uploads {1000 / m['up']:.1f} GiB/s, "
      f"CPU {1000 / m['cpu']:.1f} GiB/s, split {m['split']:.2f} ms, overlap {m['overlap']:.1f}; fit within "
      f"{100 * max(abs(e) for e in errs):.1f}%, physical {ok}")
for r in runs:
    print(f"  tune run {r['mib']:5d} MiB share {r['share']:.2f}: {1000 * r['tokens'] / r['ms']:.1f} t/s, hits {100 * r['hits'] / max(1, r['hits'] + r['misses']):.1f}%")
expert_gib = groups[0].expert_bytes / 2**30


def decode_only(trace):
    n_layer, n_used, gr, rec = trace
    return n_layer, n_used, gr, [x for x in rec if len(x[2]) // x[1] <= tune.MAX_BATCH]


def hit_rate(trace, mib):
    """demand hit rate of decode lookups, share 0"""
    up, _ = tune.replay(trace, mib, 0.0, 0)
    n_tok = tune.trace_tokens(trace)
    uses = sum(len(set(ids)) for il, n, ids in trace[3]) / max(1, n_tok)
    return 1 - up / expert_gib / uses

# ------------------------------------------------------------------ 2. calibrate on our coding runs
print("\ncalibration on the coding prompts (decode only, cold start as measured):")
print(f"{'cache MiB':>9} {'measured t/s':>12} {'predicted t/s':>13} {'error':>7} {'logged hits':>11} {'replayed hits':>13}")
for j in sorted(CODING.glob("cache*.json")):
    meas = json.loads(j.read_text())
    tr = decode_only(tune.read_trace(str(CODING / (j.stem + ".trace"))))
    up, cpu = tune.replay(tr, meas["mib"], 0.0, 0)
    pred = 1000 / tune.model_ms(m, up, cpu, 0.0)
    got = 1000 * meas["tokens"] / meas["ms"]
    log = (CODING / (j.stem + ".log")).read_text(errors="replace")
    st = tune.cache_stats(log)
    logged = 100 * st["hits"] / max(1, st["hits"] + st["misses"])
    print(f"{meas['mib']:9d} {got:12.1f} {pred:13.1f} {100 * (pred - got) / got:+6.1f}% {logged:10.1f}% {100 * hit_rate(tr, meas['mib']):12.1f}%")

# ------------------------------------------------------------------ 3. prefetch on the 48 coding traces
header = tune.read_trace(sorted(glob.glob(str(CODING / "cache*.trace")))[0])
n_layer, n_used, groups, _ = header
L, E = n_layer, groups[0].n_expert
fams = {}
for p in sorted(TRACES.glob("*.json")):
    meta = json.loads(p.read_text())
    if not isinstance(meta, dict) or not meta.get("trace_ok"):
        continue
    d = np.load(TRACES / f"{meta['id']}.ids.npy")[meta["n_prompt"]:]
    fams.setdefault(meta["family"], []).append(d)


def records(arrs):
    rec = []
    for d in arrs:
        for row in d:
            for il in range(L):
                rec.append((il, n_used, tuple(int(e) for e in row[il])))
    return rec


def next_layer_table(arrs):
    """P[l][e] = distribution over layer l+1 experts given expert e used at layer l (same token)"""
    c = np.ones((L, E, E)) * 0.01
    for d in arrs:
        for l in range(L - 1):
            a, b = d[:, l], d[:, l + 1]
            for i in range(n_used):
                for j in range(n_used):
                    np.add.at(c[l], (a[:, i], b[:, j]), 1)
    return c / c.sum(axis=2, keepdims=True)


def replay_prefetch(rec, mib, table, budget, min_p):
    """ClassLRU demand + next-layer prefetch. Returns demand GiB, prefetch GiB per token, prefetch hit share."""
    g = groups[0]
    n = tune.n_slots_of(g, mib, 0, n_used)
    c = tune.ClassLRU(g.layers, g.n_expert, n)
    demand = pre = useful = 0
    pending = {}          # (layer, expert) prefetched and not yet used
    tokens = 0
    for il, nu, ids in rec:
        if il == 0:
            tokens += 1
        for e in set(ids):
            if pending.pop((il, e), None) is not None and c.slot_map[il][e] < c.n_slots:
                useful += 1
        n_fill, _ = c.plan(il, list(ids), nu, 0, lambda k: 0)
        demand += n_fill
        if table is None or il + 1 >= L or budget == 0:
            continue
        score = sum(table[il][e] for e in set(ids)) / len(set(ids))
        nl = il + 1
        cand = [e for e in np.argsort(-score) if score[e] >= min_p and c.slot_map[nl][e] >= c.n_slots][:budget]
        for e in cand:
            s = c.victim(il)              # never evicts what layer il is using right now
            key = c.key_of[s]
            if key >= 0:
                c.slot_map[key // c.n_expert][key % c.n_expert] = c.n_slots
            else:
                c.n_filled += 1
            k = nl * c.n_expert + int(e)
            c.key_of[s] = k
            c.slot_map[nl][int(e)] = s
            if c.crf.get(k, 0.0) == 0.0:
                c.crf[k] = 1.0
            c.last_use[k] = c.clock[nl]
            c.move(s, c.class_of(k))
            pending[(nl, int(e))] = True
            pre += 1
    t = max(tokens, 1)
    return demand * expert_gib / t, pre * expert_gib / t, useful / max(pre, 1)


print("\nheld-out coding families (48 prompts, decode tokens), ClassLRU as upstream runs it, share 0:")
print(f"{'cache MiB':>9} {'prefetch':>16} {'demand GiB/tok':>14} {'prefetch GiB/tok':>16} {'useful':>7} "
      f"{'t/s a=1':>8} {'t/s a=0.5':>9} {'t/s a=0':>8}")
quick = "--quick" in sys.argv
for mib in (4045, 4854, 5663):
    for budget, min_p in ((0, 0), (1, 0.10), (2, 0.10), (2, 0.05), (4, 0.05)):
        dem = prf = use_n = 0.0
        ntok = 0
        for f, test in fams.items():
            if quick:
                test = [d[:200] for d in test]
            train = [d for ff, arrs in fams.items() if ff != f for d in arrs]
            table = next_layer_table(train) if budget else None
            rec = records(test)
            tk = sum(len(d) for d in test)
            d_, p_, u_ = replay_prefetch(rec, mib, table, budget, min_p)
            dem += d_ * tk; prf += p_ * tk; use_n += u_ * p_ * tk; ntok += tk
        dem, prf = dem / ntok, prf / ntok
        useful = use_n / ntok / prf if prf else 0.0
        tps = {a: 1000 / tune.model_ms(m, dem + a * prf, 0.0, 0.0) for a in (1.0, 0.5, 0.0)}
        label = "none" if budget == 0 else f"{budget}/layer, p>={min_p:g}"
        print(f"{mib:9d} {label:>16} {dem:14.3f} {prf:16.3f} {useful:6.0%} {tps[1.0]:8.1f} {tps[0.5]:9.1f} {tps[0.0]:8.1f}")
