"""Sizes of the tensors of a GGUF, grouped by name with the layer number taken out (no dependencies).

python3 gguf_tensors.py MODEL.gguf [-v]      -v also lists every tensor
"""
import re, struct, sys, os

f = open(sys.argv[1], "rb")
u32 = lambda: struct.unpack("<I", f.read(4))[0]
u64 = lambda: struct.unpack("<Q", f.read(8))[0]
def s():
    return f.read(u64()).decode("utf-8", "replace")
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def val(t, show):
    if t == 8:
        return s()
    if t == 9:
        at, n = u32(), u64()
        out = [val(at, False) for _ in range(n)] if (at == 8 or at == 9) else list(struct.unpack("<%d%s" % (n, FMT[at]), f.read(SIZE[at] * n)))
        return out if n <= 16 else "[%d values]" % n
    return struct.unpack("<" + FMT[t], f.read(SIZE[t]))[0]

assert f.read(4) == b"GGUF"
u32(); nt = u64(); nkv = u64()
align = 32
for _ in range(nkv):
    k = s(); v = val(u32(), True)
    if k == "general.alignment":
        align = v
    if not k.startswith("tokenizer.") or isinstance(v, (int, float)):
        print("%s = %s" % (k, str(v)[:200]))
infos = []
for _ in range(nt):
    name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; typ = u32(); off = u64()
    infos.append((off, name, typ, dims))
data0 = (f.tell() + align - 1) // align * align
end = os.path.getsize(sys.argv[1]) - data0
infos.sort()
groups = {}
for i, (off, name, typ, dims) in enumerate(infos):
    size = (infos[i + 1][0] if i + 1 < len(infos) else end) - off
    key = re.sub(r"\.\d+\.", ".N.", name)
    g = groups.setdefault(key, [0, 0, typ, dims])
    g[0] += 1; g[1] += size
    if "-v" in sys.argv:
        print("%10.1f MiB  type %2d  %s  %s" % (size / 2**20, typ, name, dims))
print("\n%d tensors, %.2f GiB of data" % (nt, end / 2**30))
for key, (n, size, typ, dims) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
    print("%10.1f MiB  x%-3d type %2d  %-44s %s" % (size / 2**20, n, typ, key, dims))
