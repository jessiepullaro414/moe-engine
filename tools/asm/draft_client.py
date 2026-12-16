"""Two code edits (thinking off), the first again with thinking, and a question; greedy. For draft-test.sh.
python3 draft_client.py PORT ggml-backend.cpp OUT.json"""
import hashlib, json, sys, urllib.request
port, src, out = sys.argv[1:4]
code = open(src, encoding="utf-8", errors="replace").read()
fn = code[code.find("static bool ggml_backend_sched_copy_input"):][:2600]
fn2 = code[code.find("static void ggml_backend_sched_prefetch_inputs"):][:2400]
rename = ("Rename the variable `input_cpy` to `input_copy` everywhere in this function and return the whole function, "
          "unchanged otherwise. No explanation.\n\n```cpp\n" + fn + "\n```")
comments = ("Return this function with a one-line comment added above each `for` loop. Keep everything else exactly as "
            "it is. No explanation.\n\n```cpp\n" + fn2 + "\n```")
tasks = [("rename", rename, False), ("comments", comments, False), ("rename+think", rename, True),
         ("question", "Explain in plain English what a hash table is and when it beats a sorted array.", True)]
def ask(text, think, n):
    b = {"temperature": 0, "max_tokens": n, "messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
ask("Write a Python function that parses a CSV line with quoted fields.", False, 400)   # warm-up
rows = []
for name, text, think in tasks:
    r = ask(text, think, 1200); t, m = r["timings"], r["choices"][0]["message"]
    s = (m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")
    rows.append({"task": name, "n": t["predicted_n"], "tps": t["predicted_per_second"], "draft": t.get("draft_n"), "acc": t.get("draft_n_accepted"),
                 "sha": hashlib.sha256(s.encode()).hexdigest()[:8], "text": s})
    print(f"  {name:13} {t['predicted_n']:5} tokens {t['predicted_per_second']:6.1f} t/s  drafts {t.get('draft_n_accepted') or 0}/{t.get('draft_n') or 0}  {rows[-1]['sha']}", flush=True)
json.dump(rows, open(out, "w"))
