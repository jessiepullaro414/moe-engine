"""Bytes of the expert tensors per stored layer of a GGUF, and their names (no dependencies).

python3 gguf_experts.py MODEL.gguf
"""
import os, struct, sys

f = open(sys.argv[1], "rb")
u32 = lambda: struct.unpack("<I", f.read(4))[0]
u64 = lambda: struct.unpack("<Q", f.read(8))[0]
def s():
    return f.read(u64()).decode("utf-8", "replace")
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def skip(t):
    if t == 8:
        s()
    elif t == 9:
        at, n = u32(), u64()
        if at in SIZE:
            f.read(SIZE[at] * n)
        else:
            for _ in range(n):
                skip(at)
    else:
        f.read(SIZE[t])

assert f.read(4) == b"GGUF"
u32(); nt = u64(); nkv = u64()
for _ in range(nkv):
    s(); skip(u32())
infos = []
for _ in range(nt):
    name = s(); nd = u32(); [u64() for _ in range(nd)]; typ = u32(); off = u64()
    infos.append((off, name, typ))
infos.sort()
per, names = {}, set()
for i, (off, name, typ) in enumerate(infos[:-1]):
    if "_exps" in name:
        layer = int(name.split(".")[1])
        per[layer] = per.get(layer, 0) + infos[i + 1][0] - off
        names.add(".".join(name.split(".")[2:]))
print("expert tensors:", sorted(names))
print("MiB per stored layer:", {l: round(per[l] / 2**20) for l in sorted(per)})
print(f"total {sum(per.values()) / 2**30:.2f} GiB of experts in {len(per)} layers")
