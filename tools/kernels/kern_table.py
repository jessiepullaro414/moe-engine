"""Per-token GPU kernel time from `nsys stats --report cuda_gpu_kern_sum --format csv` (progress lines before the table are skipped).

python3 kern_table.py KERN.csv TOKENS [TOP]
Prints the looped-layer kernels (depth_mix, loop_ctrl_down, loop_ctrl_up) and the top kernels, per token and per launch.
"""
import csv, sys

path, tokens = sys.argv[1], int(sys.argv[2])
top = int(sys.argv[3]) if len(sys.argv) > 3 else 10
lines = open(path).read().splitlines()
start = next((i for i, l in enumerate(lines) if l.startswith("Time (%)")), None)
if start is None:
    sys.exit("no CSV table in the input")
rows = list(csv.DictReader(lines[start:]))
total = sum(float(r["Total Time (ns)"]) for r in rows)
launches = sum(int(r["Instances"]) for r in rows)
print(f"  all kernels: {total / 1e6 / tokens:7.3f} ms/token, {launches / tokens:7.1f} launches/token")
ours = {"depth_mix": [0.0, 0], "loop_ctrl_down": [0.0, 0], "loop_ctrl_up": [0.0, 0]}
for r in rows:
    for k in ours:
        if k + "_f32" in r["Name"]:
            ours[k][0] += float(r["Total Time (ns)"])
            ours[k][1] += int(r["Instances"])
s = 0.0
for k, (t, n) in ours.items():
    s += t
    print(f"  {k:15s} {t / 1e6 / tokens:7.3f} ms/token  {n / tokens:6.1f} launches/token  {t / max(n, 1) / 1e3:6.2f} us/launch")
print(f"  {'the three':15s} {s / 1e6 / tokens:7.3f} ms/token  ({100 * s / total:.1f}% of GPU kernel time)")
# the dense Q8_0 matrix-vector products are untouched by the change: their time per launch shows the GPU's clock state
ref = [r for r in rows if "mul_mat_vec_q<(ggml_type)8," in r["Name"]]
if ref:
    t = sum(float(r["Total Time (ns)"]) for r in ref); n = sum(int(r["Instances"]) for r in ref)
    print(f"  {'q8_0 mat-vec':15s} {t / 1e6 / tokens:7.3f} ms/token  {n / tokens:6.1f} launches/token  {t / n / 1e3:6.2f} us/launch  (clock reference)")
print("TSV\t" + "\t".join(f"{ours[k][0] / max(ours[k][1], 1) / 1e3:.2f}" for k in ours) + f"\t{s / 1e6 / tokens:.3f}\t{total / 1e6 / tokens:.3f}"
      + (f"\t{t / n / 1e3:.2f}" if ref else "\t"))
for r in rows[:top]:
    print(f"  {float(r['Time (%)']):5.1f}%  {float(r['Total Time (ns)']) / 1e6 / tokens:7.3f} ms/token  {int(r['Instances']) / tokens:6.1f}x"
          f"  {float(r['Avg (ns)']) / 1e3:7.2f} us  {r['Name'][:80]}")
