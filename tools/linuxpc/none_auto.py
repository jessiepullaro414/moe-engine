"""A question that needs a tool, asked with tool_choice none and auto in turn, streamed and not. None must never
give a tool call, as a call or as text; auto must still give one, so nothing of the ban stays in the slot."""
import json, sys, urllib.request
base = "http://127.0.0.1:%s" % sys.argv[1]
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the project.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
MSGS = [{"role": "system", "content": "You are a coding agent. Use the tools to look at files."},
        {"role": "user", "content": "Call read_file on src/main.cpp now."}]
def ask(choice, stream, seed, tools=TOOLS, bias=None):
    body = {"messages": MSGS, "tools": tools, "tool_choice": choice, "stream": stream, "seed": seed, "max_tokens": 1500}
    if bias: body["logit_bias"] = bias
    r = urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"}), timeout=900)
    text, calls, finish = "", 0, None
    if not stream:
        c = json.load(r)["choices"][0]
        return c["message"].get("content") or "", len(c["message"].get("tool_calls") or []), c["finish_reason"]
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            for c in json.loads(line[6:]).get("choices", []):
                text += c["delta"].get("content") or ""
                calls += sum(1 for t in c["delta"].get("tool_calls") or [] if t.get("id"))
                finish = c.get("finish_reason") or finish
    return text, calls, finish
bad = 0
for seed in range(1, 11):
    for choice in ("none", "auto"):
        text, calls, finish = ask(choice, seed % 2 == 0, seed)
        astext = "<tool_call>" in text or "<function=" in text
        ok = (calls == 0 and not astext and text.strip()) if choice == "none" else (calls > 0 and not astext)
        bad += not ok
        print("%-4s seed %2d %-8s %s  calls %d  finish %-10s %s" % (choice, seed, "streamed" if seed % 2 == 0 else "", "ok  " if ok else "BAD ", calls, finish, json.dumps(text[:90])))
# a bias of the user's own on the same token does not lift the ban
text, calls, _ = ask("none", False, 1, bias=[[248058, 100]])
ok = calls == 0 and "<tool_call>" not in text; bad += not ok
print("none, with the user's own +100 on <tool_call>:", "ok" if ok else "BAD")
print("bad:", bad)
