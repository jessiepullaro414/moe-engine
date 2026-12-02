"""Summarise `nsys stats --format csv` output read from stdin (it prints progress lines first).

nsys stats --report cuda_gpu_kern_sum --format csv REP | python3 nsys_summary.py kern [N]
nsys stats --report cuda_api_sum      --format csv REP | python3 nsys_summary.py api [N]
"""
import csv, sys

kind = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 14
lines = sys.stdin.read().splitlines()
start = next((i for i, l in enumerate(lines) if l.startswith("Time (%)")), None)
if start is None:
    sys.exit("no CSV table in the input")
rows = list(csv.DictReader(lines[start:]))
if kind == "kern":
    total = sum(float(r["Total Time (ns)"]) for r in rows)
    n = sum(int(r["Instances"]) for r in rows)
    print(f"  GPU kernels: {n} launches, {total / 1e6:.0f} ms in all")
    for r in rows[:top]:
        print(f"  {float(r['Time (%)']):5.1f}%  {float(r['Total Time (ns)']) / 1e6:8.1f} ms  {int(r['Instances']):7d}x"
              f"  {float(r['Avg (ns)']) / 1e3:7.1f} us  {r['Name'][:90]}")
else:
    for r in rows[:top]:
        print(f"  api {float(r['Time (%)']):5.1f}%  {float(r['Total Time (ns)']) / 1e6:8.1f} ms  {int(r['Num Calls']):7d}x  {r['Name']}")
