"""Can the served model compact a long agent thread the way Zed asks it to? Builds an agent thread of about
TARGET tokens (a system prompt, tool definitions, and turns whose tool results are slices of SOURCE), then
sends Zed 1.30's compaction request: the same thread and tools, tool_choice "none", no token limit, and
Zed's compaction prompt as the last user message. Zed keeps only the reply's text as the summary, so the
check passes when text comes back, the reply ends normally and the whole request stays inside the context.
A reply that is a tool call written out as text is no summary and fails. SEED=n in the environment fixes the sampling.

python3 compaction_check.py PORT SOURCE TARGET_TOKENS [OUT.md]

Zed's prompt is from crates/agent_settings/src/prompts/compaction_prompt.txt at Zed 1.30.2 (610ea4b).
"""
import json, os, sys, time, urllib.request

port, src, target = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
out = sys.argv[4] if len(sys.argv) > 4 else None
base = f"http://127.0.0.1:{port}"
text = open(src, encoding="utf-8", errors="replace").read()

COMPACTION_PROMPT = """You are compacting this conversation into a handoff for another agent that will resume the work.

Include:
- Goal: what the user is ultimately trying to achieve
- State: progress so far, current blockers, and decisions made
- Context: constraints, preferences, and critical data/examples/references needed to continue
- Next: the specific steps that remain
- Pitfalls: anything tried that didn't work

Write it so the next agent can act without re-asking the user. Be concise and well-structured.
"""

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

def count(msgs):
    body = {"messages": msgs, "tools": TOOLS}
    req = urllib.request.Request(base + "/apply-template", json.dumps(body).encode(), {"Content-Type": "application/json"})
    prompt = json.load(urllib.request.urlopen(req, timeout=120))["prompt"]
    req = urllib.request.Request(base + "/tokenize", json.dumps({"content": prompt}).encode(), {"Content-Type": "application/json"})
    return len(json.load(urllib.request.urlopen(req, timeout=120))["tokens"])

msgs = [{"role": "system", "content": "You are a coding agent working in the user's C++ project. Read files with "
                                      "read_file before changing them and keep edits small."},
        {"role": "user", "content": "The CAN signal store drops frames under load. Find where frames are "
                                    "queued, explain the drop, and propose a fix. Read whatever you need."}]
pos, i, chunk = 0, 0, 16000   # characters of SOURCE per tool result (~4-5k tokens)
while True:
    n = count(msgs)
    if n >= target or pos >= len(text):
        break
    i += 1
    cid = "call_%d" % i
    msgs.append({"role": "assistant", "content": "Reading part %d of the source." % i, "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/part%d.cpp" % i})}}]})
    msgs.append({"role": "tool", "tool_call_id": cid, "content": text[pos:pos + chunk]})
    pos += chunk
msgs.append({"role": "user", "content": COMPACTION_PROMPT})
n_in = count(msgs)
print("thread: %d tool results, %d tokens with the compaction prompt" % (i, n_in))

body = {"messages": msgs, "tools": TOOLS, "tool_choice": "none", "stream": True,
        "stream_options": {"include_usage": True}}
if os.environ.get("SEED"):
    body["seed"] = int(os.environ["SEED"])
req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time()
content, reasoning, finish, usage, timings = "", "", None, None, None
with urllib.request.urlopen(req, timeout=3600) as r:
    for line in r:
        line = line.decode("utf-8").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        timings = ev.get("timings") or timings
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            finish = ch.get("finish_reason") or finish
wall = time.time() - t0
u = usage or {}
print("reply: %s tokens (%d characters of reasoning, %d of summary), finish_reason %s, %.0f s" % (
    u.get("completion_tokens"), len(reasoning), len(content), finish, wall))
if timings:
    print("read %d new tokens at %.0f t/s, generated at %.1f t/s; context at the end %d" % (
        timings.get("prompt_n", 0), timings.get("prompt_per_second", 0), timings.get("predicted_per_second", 0),
        (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)))
if out:
    open(out, "w", encoding="utf-8").write(content)
wrote_call = "<tool_call>" in content or "<function=" in content
if wrote_call:
    print("the reply has a tool call written out as text")
ok = bool(content.strip()) and finish == "stop" and not wrote_call
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
