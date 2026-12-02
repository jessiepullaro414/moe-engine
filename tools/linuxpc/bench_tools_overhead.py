"""Does sending tool definitions slow generation? The same coding request with and without 8 tools.

python3 bench_tools_overhead.py PORT [reps] [modes: greedy,t0.7,t1.0,t0.7-topk0]
"""
import json, sys, urllib.request

port = int(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
url = f"http://127.0.0.1:{port}/v1/chat/completions"
tools = [{"type": "function", "function": {"name": n, "description": "Tool " + n, "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    for n in ("read_file", "edit_file", "grep", "list_directory", "terminal", "find_path", "diagnostics", "fetch")]
msg = [{"role": "user", "content": "Write a C function that reverses a singly linked list, with a short comment on each line. Do not use tools."}]
modes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["greedy"]
samplers = {"greedy": {"temperature": 0}, "t0.7": {"temperature": 0.7, "top_p": 0.95},
            "t1.0": {"temperature": 1.0}, "t0.7-topk0": {"temperature": 0.7, "top_p": 0.95, "top_k": 0}}
for rep in range(reps):
  for mode in modes:
    for with_tools in ((False, True) if mode == "greedy" else (True,)):
        body = {"model": "x", "max_tokens": 400, "messages": msg, **samplers[mode]}
        if with_tools:
            body["tools"] = tools
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        t = r["timings"]
        label = f"{mode:10s} " + ("with tools   " if with_tools else "without tools")
        print(f"  {label}: prompt {t['prompt_n']:4d}, generated {t['predicted_n']} at {t['predicted_per_second']:.2f} t/s,"
              f" finish {r['choices'][0]['finish_reason']}", flush=True)
