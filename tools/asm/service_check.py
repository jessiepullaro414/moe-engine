"""The service as an editor's agent uses it: edits through tool calls, the model's own sampling, thinking on.
Each edit is applied and the resulting file compared with the right one, so a wrong edit counts as a failure.

python3 service_check.py PORT LLAMA_SRC LONG_SOURCE OUT.json        LLAMA_SRC is a llama.cpp tree's ggml/src

Two edits, rename a variable and comment every for loop, each in SETS different functions, with SEEDS in a short
thread and LONG_SEEDS behind about 30,000 tokens of source, and a plain question with QUESTION_SEEDS. All are
environment variables; the defaults are what we ran on the service before and after the change. OUT.json keeps what
the model wrote, so that two runs can be compared word for word.
"""
import json, os, re, sys, time, urllib.request

port, src, longsrc, out = sys.argv[1:5]
pad = open(longsrc, encoding="utf-8", errors="replace").read()[:100000]

def function(file, start):
    code = open(os.path.join(src, file), encoding="utf-8", errors="replace").read()
    i = code.index(start); return code[i:code.index("\n}\n", i) + 3]
EDITS = [(function("ggml-backend.cpp", "static bool ggml_backend_sched_copy_input"), "input_cpy", "input_copy",
          function("ggml-backend.cpp", "static void ggml_backend_sched_prefetch_inputs")),
         (function("ggml-backend.cpp", "static void ggml_backend_sched_print_assignments"), "cur_split", "split_index",
          function("ggml-alloc.c", "void ggml_gallocr_free"))]
EDIT = {"type": "function", "function": {"name": "edit_file", "description": "Replace text in a file. `old` must match the file exactly and occur once.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}}
SYSTEM = "You are a coding agent working in the user's project. Change files only with the edit_file tool. When the change is complete, say so in one short sentence."

def rename_ok(f, orig, a, b): return f == re.sub(rf"\b{a}\b", b, orig)
def comments_ok(f, orig):
    a, b = f.split("\n"), orig.split("\n")
    loops = [i for i, l in enumerate(a) if re.match(r"\s*for \(", l)]
    added = [i - 1 for i in loops if i and a[i - 1].strip().startswith("//")]
    rest = [l for l in a]
    for l in b:                                    # every original line still there, in order
        while rest and rest[0] != l:
            if not rest.pop(0).strip().startswith("//"): return False
        if not rest: return False
        rest.pop(0)
    return len(loops) == len(added) == len(re.findall(r"^\s*for \(", orig, re.M)) and not any(l.strip() for l in rest)

def ask(messages, seed, tools=True):
    b = {"messages": messages, "seed": seed, "max_tokens": 6000}
    if tools: b["tools"] = [EDIT]
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(r, timeout=1800))
    return r["choices"][0], r["timings"]

def edit_task(name, text, want, ok, seed, long):
    system = SYSTEM + ("\n\nProject source for reference:\n```cpp\n" + pad + "\n```" if long else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"{want} The file src/sched.cpp contains exactly:\n\n```cpp\n{text}```"}]
    f, n, ms, dn, da, bad, said, t0 = text, 0, 0.0, 0, 0, 0, [], time.time()
    for step in range(12):
        c, t = ask(msgs, seed)
        n += t["predicted_n"]; ms += t["predicted_ms"]; dn += t.get("draft_n") or 0; da += t.get("draft_n_accepted") or 0
        m = c["message"]; said.append(m); calls = m.get("tool_calls") or []
        if not calls: break
        msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": calls})
        for k in calls:
            try:
                a = json.loads(k["function"]["arguments"]); cnt = f.count(a["old"])
                if cnt == 1: f = f.replace(a["old"], a["new"]); res = "ok"
                else: res = f"error: old text occurs {cnt} times"; bad += 1
            except (ValueError, KeyError) as e: res = f"error: bad arguments: {e}"; bad += 1
            msgs.append({"role": "tool", "tool_call_id": k["id"], "content": res})
    return dict(task=name, long=long, seed=seed, ok=ok(f), steps=step + 1, refused=bad, n=n, tps=1000 * n / ms, drafts=dn, accepted=da, secs=time.time() - t0, ms=ms, said=said)

R = []
def show(r):
    R.append(r)
    print(f"  {r['task']:9} {'30k ' if r['long'] else 'short'} seed {r['seed']}  {'PASS' if r['ok'] else 'FAIL'}  {r['steps']:2} steps, {r['refused']} refused edits  "
          f"{r['n']:5} tokens {r['tps']:5.1f} t/s  drafts {r['accepted']}/{r['drafts']}  {r['secs']:5.0f} s", flush=True)
W1 = "Rename the variable `{}` to `{}` everywhere in this function; leave the function names it calls alone."
W2 = "Add a one-line comment directly above each `for` loop in this function and change nothing else."
env = lambda name, default: [int(x) for x in os.environ.get(name, default).split()]
ask([{"role": "user", "content": "Write a Python function that parses a CSV line with quoted fields."}], 1, False)   # warm-up
for long, seeds in ((False, env("SEEDS", "1 2 3")), (True, env("LONG_SEEDS", "1 2"))):
    for seed in seeds:
        for k in env("SETS", "1"):
            f1, a, b, f2 = EDITS[k - 1]; tag = "" if k == 1 else str(k)
            show(edit_task("rename" + tag, f1, W1.format(a, b), lambda f: rename_ok(f, f1, a, b), seed, long))
            show(edit_task("comments" + tag, f2, W2, lambda f: comments_ok(f, f2), seed, long))
for seed in env("QUESTION_SEEDS", "1 2 3"):
    c, t = ask([{"role": "user", "content": "Explain in plain English what a hash table is and when it beats a sorted array."}], seed, False)
    show(dict(task="question", long=False, seed=seed, ok=bool(c["message"].get("content")), steps=1, refused=0, n=t["predicted_n"], tps=t["predicted_per_second"],
              drafts=t.get("draft_n") or 0, accepted=t.get("draft_n_accepted") or 0, secs=t["predicted_ms"] / 1000, ms=t["predicted_ms"], said=[c["message"]]))
json.dump(R, open(out, "w"), indent=1)
