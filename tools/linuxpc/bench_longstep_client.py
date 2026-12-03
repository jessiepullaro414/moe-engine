"""Mid-size prompt steps at long context, with the same prompts for every server setup.

python3 bench_longstep_client.py PORT CODE_SOURCE OUT.json [cycles]

Each request is a ~12,000-token prefix of code (the same every time) followed by a different ~500-token
piece and a question, with 300 tokens generated. The first request reads everything; each later one
reuses the prefix from the server's cache and reads only what follows its last usable checkpoint.
Prints per request: tokens read, tokens reused, seconds to read, generation speed.
"""
import json, sys, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
cycles = int(sys.argv[4]) if len(sys.argv) > 4 else 4
code = open(src, encoding="utf-8", errors="replace").read()
prefix = "// Part of a C++ source file follows.\n" + code[:36000]
rows = []
for c in range(cycles + 1):
    piece = code[40000 + c * 1700:40000 + c * 1700 + 1500]
    prompt = prefix + "\n// ---- another part ----\n" + piece + "\n// Explain the part above in plain English:\n"
    body = {"prompt": prompt, "n_predict": 300, "cache_prompt": True, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
    row = {"cycle": c, "read": t["prompt_n"], "reused": t.get("cache_n", 0), "read_s": t["prompt_ms"] / 1000, "gen_tps": t["predicted_per_second"]}
    rows.append(row)
    print(f"  {'first' if c == 0 else 'step ' + str(c)}: read {row['read']:5d} new + {row['reused']:5d} reused in {row['read_s']:5.1f} s,"
          f" then 300 generated at {row['gen_tps']:.2f} t/s", flush=True)
json.dump(rows, open(out, "w"), indent=1)
