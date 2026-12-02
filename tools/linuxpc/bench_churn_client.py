"""GPU-route prompt batches after generation: the page cache drifts toward generation's experts, and
the next prompt batch copies every expert. Alternates a ~600-token prompt (read in full, so it takes
the GPU route) with ~1,500 generated tokens, N cycles; prints each prompt's read time.

python3 bench_churn_client.py PORT CODE_SOURCE OUT.json [cycles]
"""
import json, sys, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
cycles = int(sys.argv[4]) if len(sys.argv) > 4 else 4
base = f"http://127.0.0.1:{port}"
code = open(src, encoding="utf-8", errors="replace").read()

def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

rows = []
for c in range(cycles):
    # a different 600-token slice each cycle, read in full
    p = "// Summarise this code.\n" + code[20000 + c * 2600:20000 + c * 2600 + 2300]
    t = post("/completion", {"prompt": p, "n_predict": 1, "cache_prompt": False, "temperature": 0})["timings"]
    g = post("/completion", {"prompt": "Write a long, detailed tutorial on linked lists in C.", "n_predict": 1500,
                             "cache_prompt": False, "temperature": 0, "ignore_eos": True})["timings"]
    row = {"cycle": c + 1, "prompt_n": t["prompt_n"], "prompt_s": t["prompt_ms"] / 1000, "gen_tps": g["predicted_per_second"]}
    rows.append(row)
    print(f"  cycle {row['cycle']}: {row['prompt_n']} prompt tokens read in {row['prompt_s']:5.1f} s; then 1500 generated at {row['gen_tps']:.2f} t/s", flush=True)
json.dump(rows, open(out, "w"), indent=1)
