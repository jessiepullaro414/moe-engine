"""Mid-size prompt steps at long context, with the same prompts for every server setup.

python3 bench_longstep_client.py PORT CODE_SOURCE OUT.json [cycles]

Each request is a ~12,000-token prefix of code (the same every time) followed by a different ~500-token
piece and a question, with 300 tokens generated. The first request reads everything; each later one
reuses the prefix from the server's cache and reads only what follows its last usable checkpoint.
Prints per request: tokens read, tokens reused, seconds to read, generation speed.

A sampler thread (every 0.1 s) also reads system counters, and each row gets them for the prompt part of
the request (from sending it until prompt_ms later) and for the generation part: storage bytes read
(/proc/diskstats, whole disks), major page faults, file pages refaulted after eviction (workingset_refault_file),
pages the kernel reclaimed (pgsteal), CPU iowait share, and the page cache size at the start of the step.
"""
import json, sys, threading, time, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
cycles = int(sys.argv[4]) if len(sys.argv) > 4 else 4
code = open(src, encoding="utf-8", errors="replace").read()
prefix = "// Part of a C++ source file follows.\n" + code[:36000]

def disks():
    names = set()
    for line in open("/proc/partitions").read().split("\n")[2:]:
        f = line.split()
        if len(f) == 4 and (f[3].startswith("nvme") and "p" not in f[3][4:] or f[3].startswith("sd") and f[3][-1].isalpha()):
            names.add(f[3])
    return names
DISKS = disks()

def counters():
    c = {}
    rd = 0
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] in DISKS:
            rd += int(f[5]) * 512
    c["read_b"] = rd
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k in ("pgmajfault", "workingset_refault_file", "pswpin", "pswpout"):
            c[k] = int(v)
        elif k.startswith("pgsteal_"):
            c["pgsteal"] = c.get("pgsteal", 0) + int(v)
    cpu = open("/proc/stat").readline().split()[1:]
    c["cpu_total"] = sum(int(x) for x in cpu[:8])
    c["cpu_iowait"] = int(cpu[4])
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("Cached", "MemFree", "MemAvailable"):
            c[k] = int(v.split()[0]) * 1024
    return c

samples = []  # (time, counters)
stop = False
def sampler():
    while not stop:
        samples.append((time.time(), counters()))
        time.sleep(0.1)
th = threading.Thread(target=sampler, daemon=True)
th.start()

def at(t):
    """the last sample at or before t"""
    best = samples[0]
    for s in samples:
        if s[0] <= t:
            best = s
        else:
            break
    return best[1]

def delta(t0, t1):
    a, b = at(t0), at(t1)
    d = {k: b[k] - a[k] for k in ("read_b", "pgmajfault", "workingset_refault_file", "pgsteal", "pswpin", "pswpout", "cpu_total", "cpu_iowait")}
    return {"read_mb": d["read_b"] / 1e6, "majflt": d["pgmajfault"], "refault": d["workingset_refault_file"],
            "pgsteal": d["pgsteal"], "pswpin": d["pswpin"], "pswpout": d["pswpout"],
            "iowait": d["cpu_iowait"] / d["cpu_total"] if d["cpu_total"] else 0.0}

rows = []
for c in range(cycles + 1):
    piece = code[40000 + c * 1700:40000 + c * 1700 + 1500]
    prompt = prefix + "\n// ---- another part ----\n" + piece + "\n// Explain the part above in plain English:\n"
    body = {"prompt": prompt, "n_predict": 300, "cache_prompt": True, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    time.sleep(0.25)
    t0 = time.time()
    c0 = at(t0)
    t = json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
    t2 = time.time()
    time.sleep(0.25)
    t1 = t0 + t["prompt_ms"] / 1000
    row = {"cycle": c, "read": t["prompt_n"], "reused": t.get("cache_n", 0), "read_s": t["prompt_ms"] / 1000, "gen_tps": t["predicted_per_second"],
           "cached_gb_before": c0["Cached"] / 1e9, "avail_gb_before": c0["MemAvailable"] / 1e9,
           "prompt": delta(t0, t1), "gen": delta(t1, t2)}
    rows.append(row)
    p, g = row["prompt"], row["gen"]
    print(f"  {'first' if c == 0 else 'step ' + str(c)}: read {row['read']:5d} new + {row['reused']:5d} reused in {row['read_s']:5.1f} s,"
          f" then 300 generated at {row['gen_tps']:.2f} t/s | prompt: {p['read_mb']:7.0f} MB read, {p['majflt']:7d} majflt,"
          f" {p['refault']:7d} refault, iowait {100 * p['iowait']:4.1f}% | gen: {g['read_mb']:6.0f} MB, {g['majflt']:6d} majflt"
          f" | cached {row['cached_gb_before']:.2f} GB, avail {row['avail_gb_before']:.2f} GB", flush=True)
stop = True
json.dump(rows, open(out, "w"), indent=1)
