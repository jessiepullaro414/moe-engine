"""A coding conversation against a running llama-server: does each turn re-read the whole prompt?

python3 bench_multiturn_client.py PORT SOURCE_FILE OUT.json [turns]

Turn 1 sends ~4,000 tokens of a code file and a question; each later turn sends the conversation
back as chat clients do (earlier answers without their reasoning) plus a new short question.
Records per turn: prompt tokens read (prompt_n), tokens reused from the cache (cache_n), time to
read them, generated tokens and speed.
"""
import json, sys, time, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
turns = int(sys.argv[4]) if len(sys.argv) > 4 else 4
url = f"http://127.0.0.1:{port}/v1/chat/completions"
code = open(src, encoding="utf-8", errors="replace").read()[:14000]
questions = [
    "In two sentences, what does this code do?",
    "Which function would you change to add a new backend? Answer in one sentence.",
    "Is there any obvious bug in the first function? Answer in one or two sentences.",
    "Suggest one name for a helper that this file is missing, with a one-line reason.",
    "Summarise our conversation in one sentence.",
]
msgs = [{"role": "user", "content": "Here is some C++:\n\n```cpp\n" + code + "\n```\n\n" + questions[0]}]
rows = []
for i in range(turns):
    body = {"model": "x", "temperature": 0, "max_tokens": 800, "messages": msgs}
    t0 = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    t = r["timings"]
    row = {"turn": i + 1, "read": t["prompt_n"], "reused": t.get("cache_n", 0), "read_s": t["prompt_ms"] / 1000,
           "gen": t["predicted_n"], "gen_tps": t["predicted_per_second"], "wall_s": time.time() - t0}
    rows.append(row)
    print(f"  turn {row['turn']}: read {row['read']:5d} new + {row['reused']:5d} reused tokens in {row['read_s']:5.1f} s,"
          f" generated {row['gen']:4d} at {row['gen_tps']:4.1f} t/s, {row['wall_s']:5.1f} s in all", flush=True)
    msgs.append({"role": "assistant", "content": r["choices"][0]["message"].get("content") or ""})
    msgs.append({"role": "user", "content": questions[(i + 1) % len(questions)]})
json.dump(rows, open(out, "w"), indent=1)
