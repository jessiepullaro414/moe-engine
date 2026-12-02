"""Generation speed and output identity for speculative decoding tests.

python3 bench_spec_client.py PORT CODE_SOURCE OUT.json

Four greedy requests: two edits whose answers repeat much of the given code (where drafting from the
prompt can help) and two questions answered in new words. Records generation speed, speculative
acceptance if the server reports it, and a hash of each answer so runs can be compared for identity.
"""
import hashlib, json, sys, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
code = open(src, encoding="utf-8", errors="replace").read()
fn = code[code.find("static bool ggml_backend_sched_copy_input"):][:2600]
fn2 = code[code.find("static void ggml_backend_sched_prefetch_inputs"):][:2400]
tasks = [
    ("edit-rename", "Rename the variable `input_cpy` to `input_copy` everywhere in this function and return the whole "
                    "function, unchanged otherwise. No explanation.\n\n```cpp\n" + fn + "\n```"),
    ("edit-comments", "Return this function with a one-line comment added above each `for` loop. Keep everything "
                      "else exactly as it is. No explanation.\n\n```cpp\n" + fn2 + "\n```"),
    ("question-1", "Explain in plain English what a hash table is and when it beats a sorted array."),
    ("question-2", "Write a Python function that parses a CSV line with quoted fields, and explain it briefly."),
]
rows = []
for name, prompt in tasks:
    body = {"model": "x", "temperature": 0, "max_tokens": 700, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    t = r["timings"]
    m = r["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
    row = {"task": name, "gen": t["predicted_n"], "tps": t["predicted_per_second"],
           "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
           "sha": hashlib.sha256(text.encode()).hexdigest()[:12]}
    rows.append(row)
    acc = f", drafts {row['draft_accepted']}/{row['draft_n']} accepted" if row["draft_n"] else ""
    print(f"  {name:13s} {row['gen']:4d} tokens at {row['tps']:5.2f} t/s{acc}  [{row['sha']}]", flush=True)
json.dump(rows, open(out, "w"), indent=1)
