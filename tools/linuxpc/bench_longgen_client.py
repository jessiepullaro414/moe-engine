"""Generation speed at long context (about 30,000-38,000 tokens already in the context).

python3 bench_longgen_client.py PORT CODE_SOURCE OUT.json [TARGET_TOKENS=34000] [RUNS=3] [N_PREDICT=300]

Builds one prompt of about TARGET_TOKENS tokens (code, trimmed with the server's /tokenize), then sends it
RUNS times with a different short question at the end of each, cache_prompt true. The first run reads the
whole prompt; later ones reuse the prefix, so their generation speed is measured with the same context.
Prints per run: tokens read, tokens reused, seconds to read, generation speed.
"""
import json, sys, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
target = int(sys.argv[4]) if len(sys.argv) > 4 else 34000
runs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
npred = int(sys.argv[6]) if len(sys.argv) > 6 else 300
base = f"http://127.0.0.1:{port}"


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


code = open(src, encoding="utf-8", errors="replace").read()
head = "// Part of a C++ source file follows.\n"
n_chars = int(target * 3.4)  # first guess, then correct from the real token count
for _ in range(4):
    n = len(post("/tokenize", {"content": head + code[:n_chars]})["tokens"])
    if abs(n - target) < 200:
        break
    n_chars = int(n_chars * target / n)
if len(code) < n_chars:
    sys.exit(f"source too short: need {n_chars} characters, have {len(code)}")
prefix = head + code[:n_chars]
print(f"  prompt prefix: {n} tokens", flush=True)
questions = ["Explain the code above in plain English:\n", "List the main functions above and what each does:\n",
             "Describe any bugs you can see in the code above:\n"]
rows = []
for r in range(runs):
    prompt = prefix + "\n// " + questions[r % len(questions)]
    t = post("/completion", {"prompt": prompt, "n_predict": npred, "cache_prompt": True, "temperature": 0,
                             "ignore_eos": True})["timings"]
    row = {"run": r, "read": t["prompt_n"], "reused": t.get("cache_n", 0), "read_s": t["prompt_ms"] / 1000,
           "gen_tps": t["predicted_per_second"], "context": t["prompt_n"] + t.get("cache_n", 0) + npred}
    rows.append(row)
    print(f"  run {r + 1}: read {row['read']:6d} new + {row['reused']:6d} reused in {row['read_s']:6.1f} s,"
          f" then {npred} generated at {row['gen_tps']:.2f} t/s (context to ~{row['context']})", flush=True)
json.dump(rows, open(out, "w"), indent=1)
