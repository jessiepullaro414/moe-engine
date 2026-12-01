"""Checks moe-trace output from tools/check-trace.sh.

python3 -I analysis/check_trace.py /root/moe-engine/traces/check

- plain vs trace: tracing must not change what the model writes (same greedy output).
- every token/layer has 4 distinct expert ids (or is marked skipped), weights sum to 1.
- trace (experts partly on GPU) vs trace-cpu (all experts in RAM): same router picks,
  up to floating-point differences between the CPU and GPU kernels.
"""
import json, sys
from pathlib import Path
import numpy as np

SKIPPED, MISSING = 254, 255
root = Path(sys.argv[1])
ids_of = lambda run, pid: np.load(root / run / f"{pid}.ids.npy")
meta = lambda run, pid: json.loads((root / run / f"{pid}.json").read_text())

ok = True
for p in sorted((root / "trace").glob("*.json")):
    if p.name == "summary.json":
        continue
    pid = p.stem
    plain, tr, cpu = meta("plain", pid), meta("trace", pid), meta("trace-cpu", pid)
    same_out = plain["output_hash"] == tr["output_hash"]
    ids, w = ids_of("trace", pid), np.load(root / "trace" / f"{pid}.w.npy")
    live = ids[..., 0] != SKIPPED
    distinct = all(len(set(r)) == len(r) for r in ids[live].reshape(-1, ids.shape[2]).tolist())
    wsum = w.sum(axis=2)[live]
    skipped_layers = sorted(set(np.where(~live)[1].tolist()))
    c = ids_of("trace-cpu", pid)
    n = min(len(ids), len(c))
    a, b = np.sort(ids[:n], axis=2), np.sort(c[:n], axis=2)
    agree = (a == b).all(axis=2)[live[:n]].mean()
    first_diff = np.where(~(a == b).all(axis=(1, 2)))[0]
    print(f"{pid}: rows {len(ids)} (prompt {tr['n_prompt']}), missing {tr['missing_ids']}, skipped {tr['skipped_ids']} "
          f"in layers {skipped_layers}")
    print(f"  output same with/without tracing: {same_out}; gen {plain['gen_tps']:.1f} -> {tr['gen_tps']:.1f} t/s "
          f"({100 * (1 - tr['gen_tps'] / plain['gen_tps']):.1f}% slower)")
    print(f"  ids distinct: {distinct}; weight sums {wsum.min():.5f}..{wsum.max():.5f}")
    print(f"  GPU vs CPU experts: same picks for {100 * agree:.2f}% of token-layers; "
          f"output same: {tr['output_hash'] == cpu['output_hash']}; first differing row: "
          f"{first_diff[0] if len(first_diff) else 'none'}")
    ok &= same_out and tr["missing_ids"] == 0 and distinct and abs(wsum - 1).max() < 1e-3
print("PASS" if ok else "FAIL")
