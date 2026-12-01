"""Breaks a generated token down from an Nsight Systems sqlite export (tools/profile-cache.sh).

python3 -I analysis/profile_token.py /root/moe-engine/bench/prof cache4854 ncmoe12

Window: the last ms_gen milliseconds of GPU activity (ms_gen from the run's own json),
so it covers only token generation, not loading or the prompt.
"""
import glob, json, sqlite3, sys
from collections import Counter

DIR = sys.argv[1]


def union(iv):
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def gaps(iv, w0, w1):
    out, last = [], w0
    for s, e in sorted(iv):
        if s > last:
            out.append(s - last)
        last = max(last, e)
    if w1 > last:
        out.append(w1 - last)
    return out


def analyse(name):
    meta = [json.load(open(f)) for f in glob.glob(f"{DIR}/{name}/*.json") if not f.endswith("summary.json")][0]
    n_tok, ms_gen = meta["n_gen"], meta["ms_gen"]
    db = sqlite3.connect(f"{DIR}/{name}.sqlite")
    k = db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    mc = db.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    w1 = max(e for _, e in k + [(s, e) for s, e, _, _ in mc])
    w0 = w1 - int(ms_gen * 1e6)
    kin = [(s, e) for s, e in k if s >= w0]
    mcin = [(s, e, b, c) for s, e, b, c in mc if s >= w0]
    busy = union(kin + [(s, e) for s, e, _, _ in mcin])
    g = gaps(kin + [(s, e) for s, e, _, _ in mcin], w0, w1)
    names = dict(db.execute("select id, value from StringIds"))
    rt = db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start >= ?", (w0,)).fetchall()
    calls = Counter(); ctime = Counter()
    for s, e, n in rt:
        nm = names[n].split("_v")[0]
        calls[nm] += 1; ctime[nm] += e - s
    kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
    cp = Counter(); cpb = Counter(); cpt = Counter()
    for s, e, b, c in mcin:
        kk = kinds.get(c, str(c)); cp[kk] += 1; cpb[kk] += b; cpt[kk] += e - s
    per = lambda v: v / n_tok
    kn = Counter(); kt = Counter()
    for nm, s, e in db.execute("""select s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k
                                  join StringIds s on s.id = k.shortName where k.start >= ?""", (w0,)):
        kn[nm] += 1; kt[nm] += e - s
    r = {
        "name": name, "tokens": n_tok, "ms_per_token": ms_gen / n_tok,
        "gpu_busy_ms": per(busy) / 1e6, "gpu_idle_ms": per((w1 - w0) - busy) / 1e6,
        "kernel_ms": per(union(kin)) / 1e6, "kernels": per(len(kin)),
        "gaps_over_20us": per(sum(1 for x in g if x > 20_000)), "idle_in_gaps_over_20us_ms": per(sum(x for x in g if x > 20_000)) / 1e6,
        "calls": {c: (round(per(calls[c]), 1), round(per(ctime[c]) / 1e6, 3)) for c, _ in calls.most_common(8)},
        "copies": {c: (round(per(cp[c]), 1), round(per(cpb[c]) / 2**20, 2), round(per(cpt[c]) / 1e6, 3)) for c in cp},
        "top_kernels": [(n[:60], round(per(kn[n]), 1), round(per(kt[n]) / 1e6, 3)) for n, _ in kt.most_common(6)],
    }
    return r


rows = [analyse(n) for n in sys.argv[2:]]
for r in rows:
    print(f"\n=== {r['name']}: {r['tokens']} tokens, {r['ms_per_token']:.2f} ms per token")
    print(f"  GPU busy {r['gpu_busy_ms']:.2f} ms, idle {r['gpu_idle_ms']:.2f} ms per token "
          f"({r['gaps_over_20us']:.1f} idle gaps > 20 us, {r['idle_in_gaps_over_20us_ms']:.2f} ms in them)")
    print(f"  kernels: {r['kernels']:.0f} per token, {r['kernel_ms']:.2f} ms")
    print("  CUDA API per token (calls, host ms):")
    for c, (n, t) in r["calls"].items():
        print(f"    {c:28} {n:7.1f}  {t:7.3f} ms")
    print("  top kernels per token (count, GPU ms):")
    for n, c, t in r["top_kernels"]:
        print(f"    {n:60} {c:6.1f}  {t:7.3f} ms")
    print("  copies per token (count, MiB, GPU ms):")
    for c, (n, b, t) in r["copies"].items():
        print(f"    {c:5} {n:7.1f}  {b:8.2f} MiB  {t:7.3f} ms")
json.dump(rows, open(f"{DIR}/token-breakdown.json", "w"), indent=1)
