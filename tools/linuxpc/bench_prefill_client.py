"""Prompt-reading speed of a running llama-server, with long coding prompts.

python3 bench_prefill_client.py PORT SOURCE_FILE OUT.json [sizes in tokens, comma separated] [reps]

Each prompt asks a question about the first part of SOURCE_FILE (a code file), cut so the prompt is
about N tokens (the server's tokenizer measures it). cache_prompt is off, so every request reads its
whole prompt; n_predict 1, so the time is prompt reading. Prints and saves prompt tokens, ms and t/s.
"""
import json, sys, time, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
sizes = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1024,2048,4096,7000").split(",")]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
url = f"http://127.0.0.1:{port}"
code = open(src, encoding="utf-8", errors="replace").read()

def post(path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def n_tokens(text):
    return len(post("/tokenize", {"content": text})["tokens"])

def prompt_of(n):
    # binary search on characters for an n-token prompt
    lo, hi = 0, len(code)
    head = "Explain what the following C++ code does, function by function.\n\n```cpp\n"
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if n_tokens(head + code[:mid]) < n:
            lo = mid
        else:
            hi = mid
    return head + code[:lo] + "\n```\n"

results = []
for n in sizes:
    p = prompt_of(n)
    for r in range(reps):
        t0 = time.time()
        res = post("/completion", {"prompt": p, "n_predict": 1, "cache_prompt": False, "temperature": 0})
        t = res["timings"]
        row = {"target": n, "rep": r, "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"],
               "prompt_tps": t["prompt_per_second"], "wall_s": time.time() - t0}
        results.append(row)
        print(f"  prompt {row['prompt_n']:5d} tokens  {row['prompt_tps']:7.1f} t/s  ({row['prompt_ms'] / 1000:6.1f} s)", flush=True)
json.dump(results, open(out, "w"), indent=1)
