"""One request of an agent thread that starts with the ~12.6k-token preamble of bench_threads_client.py.

python3 ask_preamble.py PORT PREAMBLE_SOURCE A|B
Prints tokens read and reused, time, generation speed and a hash of the answer.
"""
import hashlib, json, sys, urllib.request

port, src, which = sys.argv[1], sys.argv[2], sys.argv[3]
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
q = {"A": "Which build options does this project describe for CUDA? Answer briefly, without tools.",
     "B": "Summarise the project notes in two sentences, without tools."}[which]
body = {"model": "x", "temperature": 0, "max_tokens": 300, "tools": tools,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600))
t = r["timings"]
m = r["choices"][0]["message"]
sha = hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")).encode()).hexdigest()[:12]
print(f"  thread {which}: read {t['prompt_n']} new + {t.get('cache_n', 0)} reused in {t['prompt_ms'] / 1000:.1f} s,"
      f" generated {t['predicted_n']} at {t['predicted_per_second']:.2f} t/s [{sha}]")
