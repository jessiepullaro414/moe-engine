"""Two agent threads sharing one long preamble, as a coding editor sends them (Zed's agent: ~13k tokens
of instructions and tool definitions before the user's first message).

python3 bench_threads_client.py PORT PREAMBLE_SOURCE OUT.json [turns in thread A before thread B, default 2]

The preamble is a system message cut from PREAMBLE_SOURCE (~12k tokens) plus eight tool definitions.
Requests, in order: A1, A2 (thread A, second turn), B1 (a new thread), A3 (back to thread A), B2.
Per request: tokens read (prompt_n), tokens reused (cache_n), time to read, generation speed.
"""
import hashlib, json, sys, time, urllib.request

port, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
text = open(src, encoding="utf-8", errors="replace").read()

def tool(name, desc, props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": list(props)}}}

tools = [
    tool("read_file", "Read a file of the project.", {"path": "Path relative to the project root"}),
    tool("edit_file", "Replace text in a file.", {"path": "File path", "old": "Exact text to replace", "new": "Replacement"}),
    tool("grep", "Search the project with a regular expression.", {"regex": "Pattern", "glob": "Optional file glob"}),
    tool("list_directory", "List a directory.", {"path": "Directory path"}),
    tool("terminal", "Run a shell command in the project.", {"command": "Command line"}),
    tool("find_path", "Find files by glob.", {"glob": "Glob pattern"}),
    tool("diagnostics", "Compiler and linter errors for a file.", {"path": "File path"}),
    tool("fetch", "Fetch a URL as text.", {"url": "URL"}),
]
system = ("You are a careful coding agent working in the user's project. Use the tools to read before you "
          "edit, keep changes small, and explain what you changed.\n\nProject notes:\n" + text[:40000])

def ask(msgs, label):
    body = {"model": "x", "temperature": 0, "max_tokens": 600, "messages": msgs, "tools": tools}
    t0 = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    t = r["timings"]
    row = {"req": label, "read": t["prompt_n"], "reused": t.get("cache_n", 0), "read_s": t["prompt_ms"] / 1000,
           "gen": t["predicted_n"], "gen_tps": t["predicted_per_second"], "wall_s": time.time() - t0}
    print(f"  {label}: read {row['read']:5d} new + {row['reused']:5d} reused in {row['read_s']:5.1f} s,"
          f" generated {row['gen']:3d} at {row['gen_tps']:4.1f} t/s", flush=True)
    m = r["choices"][0]["message"]
    row["sha"] = hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")).encode()).hexdigest()[:12]
    print(f"      answer {row['sha']}", flush=True)
    return row, {"role": "assistant", "content": m.get("content") or ""}

rows = []
a_turns = int(sys.argv[4]) if len(sys.argv) > 4 else 2
follow = ["And for Vulkan? One sentence.", "Which one would you pick for an RTX A2000? One sentence.",
          "Name one build flag for debugging. One sentence.", "Is ccache mentioned? One sentence.",
          "Which backend needs the most setup? One sentence.", "Name one option for CPU builds. One sentence.",
          "What does the README say about models? One sentence.", "Is there a Docker option? One sentence.",
          "Which section would a beginner read first? One sentence.", "One risk when building for CUDA? One sentence."]
A = [{"role": "system", "content": system}, {"role": "user", "content": "Which build options does this project describe for CUDA? Answer briefly, without tools."}]
for k in range(a_turns):
    row, a = ask(A, f"A{k + 1}"); rows.append(row); A += [a, {"role": "user", "content": follow[k % len(follow)]}]
B = [{"role": "system", "content": system}, {"role": "user", "content": "Summarise the project notes in two sentences, without tools."}]
row, b = ask(B, "B1"); rows.append(row); B += [b, {"role": "user", "content": "What is the first section about? One sentence."}]
row, a = ask(A, f"A{a_turns + 1}"); rows.append(row)
row, b = ask(B, "B2"); rows.append(row)
json.dump(rows, open(out, "w"), indent=1)
