"""Does the served model call tools the way a coding editor needs? Three checks against llama-server's
OpenAI-compatible API, streamed as an editor streams:

python3 toolcall_check.py PORT [MODEL_NAME]

1. A question that needs a file: the reply must be a tool call to read_file with a JSON argument.
2. The file's contents sent back as the tool result: the reply must be text that uses them.
3. A question that needs two files: both must be asked for (in one reply or two).
Prints what came back, the time to the first token and the speed, and PASS or FAIL per check.
"""
import json, sys, time, urllib.request

port = int(sys.argv[1])
model = sys.argv[2] if len(sys.argv) > 2 else "any"
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def tool(name, desc, props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": list(props)}}}

TOOLS = [
    tool("read_file", "Read a file of the project.", {"path": "Path relative to the project root"}),
    tool("edit_file", "Replace text in a file.", {"path": "File path", "old": "Exact text to replace", "new": "Replacement"}),
    tool("grep", "Search the project with a regular expression.", {"regex": "Pattern"}),
    tool("terminal", "Run a shell command in the project.", {"command": "Command line"}),
]
SYSTEM = ("You are a coding agent working in the user's project. You cannot see any file until you read it "
          "with the read_file tool. Never guess a file's contents.")
FILES = {
    "config/limits.toml": "[upload]\nmax_mb = 37\nretries = 4\n",
    "src/upload.py": "import tomllib\n\ndef limit():\n    with open('config/limits.toml', 'rb') as f:\n"
                     "        return tomllib.load(f)['upload']['max_mb'] * 1024 * 1024\n",
}

def ask(messages):
    body = {"model": model, "messages": messages, "tools": TOOLS, "stream": True, "max_tokens": 4000,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first = time.time(), None
    text, reasoning, calls, finish, usage, timings = "", "", {}, None, None, None
    with urllib.request.urlopen(req, timeout=1200) as r:
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                    first = time.time() - t0
                text += d.get("content") or ""
                reasoning += d.get("reasoning_content") or ""
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function", {})
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    calls = [calls[i] for i in sorted(calls)]
    speed = (timings or {}).get("predicted_per_second")
    print("    first token after %.1f s, %s tokens%s, finish_reason %s, %d reasoning characters" % (
        first or -1, (usage or {}).get("completion_tokens"), ", %.1f t/s" % speed if speed else "", finish, len(reasoning)))
    return text, calls, finish

def assistant_turn(text, calls):
    m = {"role": "assistant", "content": text or None}
    if calls:
        m["tool_calls"] = [{"id": c["id"] or "call_%d" % i, "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}} for i, c in enumerate(calls)]
    return m

def parsed(calls):
    out = []
    for c in calls:
        try:
            out.append((c["name"], json.loads(c["arguments"])))
        except ValueError:
            out.append((c["name"], None))
    return out

ok_all = True
def verdict(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print("  %s  %s: %s" % ("PASS" if ok else "FAIL", name, detail))

# 1 and 2
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "What is the upload size limit in megabytes? It is set in config/limits.toml."}]
text, calls, finish = ask(msgs)
p = parsed(calls)
ok = finish == "tool_calls" and any(n == "read_file" and a and a.get("path", "").lstrip("./") == "config/limits.toml" for n, a in p)
verdict("tool call", ok, json.dumps(p) if calls else "no tool call; text: %r" % text[:200])
if ok:
    msgs.append(assistant_turn(text, calls))
    for i, c in enumerate(calls):
        a = p[i][1] or {}
        msgs.append({"role": "tool", "tool_call_id": c["id"] or "call_%d" % i,
                     "content": FILES.get(a.get("path", "").lstrip("./"), "error: no such file")})
    text, calls, finish = ask(msgs)
    verdict("answer from the tool result", "37" in text and not calls, repr(text[:200]))

# 3
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Read src/upload.py and config/limits.toml, then tell me how many bytes limit() returns."}]
want, seen = set(FILES), set()
for step in range(4):
    text, calls, finish = ask(msgs)
    if not calls:
        break
    msgs.append(assistant_turn(text, calls))
    for i, (n, a) in enumerate(parsed(calls)):
        path = (a or {}).get("path", "").lstrip("./")
        if n == "read_file" and path in FILES:
            seen.add(path)
        msgs.append({"role": "tool", "tool_call_id": calls[i]["id"] or "call_%d" % i,
                     "content": FILES.get(path, "error: no such file")})
digits = text.replace(",", "").replace("_", "").replace(" ", "")
verdict("two files, then the sum", seen == want and "38797312" in digits,
        "read %s in %d steps; text: %r" % (sorted(seen), step, text[-200:]))
print("ALL PASS" if ok_all else "SOME FAILED")
