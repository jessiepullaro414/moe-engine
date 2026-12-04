#!/bin/bash
# Can a restarted server start a new agent thread from a preamble saved to disk? The service's
# settings plus --slot-save-path: thread A reads the ~12.6k-token preamble, the slot is saved, the
# server restarts and restores it, then thread B (same preamble, new question) is timed and its
# answer compared with the same request on a fresh server without the restore.
#   bash slot-persist-test.sh      (CTX=40960 CTXCP=3 for the service's settings; BIN= another build's bin directory)
set -uo pipefail
B=~/moe-bench; bin=${BIN:-~/src/llama.cpp/build/bin}
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
E='ffn_(gate_up|down)_exps\.(weight|scale)'
S=$B/slots; mkdir -p $S; rm -f $S/preamble.bin
port=8099
cat ~/src/llama.cpp/docs/build.md ~/src/llama.cpp/README.md > $B/preamble-source.md
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
start() {
  GGML_OP_OFFLOAD_MIN_BATCH=192 $bin/llama-server -m "$M" --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-32768} -np 1 -lv 4 \
    -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp ${CTXCP:-6} -ot "blk\.(6)\.$E=CUDA0" -cmoe --slot-save-path $S/ >> $B/persist.log 2>&1 &
  pid=$!
  for i in $(seq 1 300); do curl -sf localhost:$port/health > /dev/null && break; sleep 1; done
}
stop() { kill $pid; for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; }
ask() {  # thread-letter
  python3 - $port $B/preamble-source.md $1 <<'EOF'
import hashlib, json, sys, urllib.request
port, src, which = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src, encoding="utf-8", errors="replace").read()
def tool(name, desc, props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}
tools = [tool("read_file", "Read a file of the project.", {"path": "Path relative to the project root"}),
    tool("edit_file", "Replace text in a file.", {"path": "File path", "old": "Exact text to replace", "new": "Replacement"}),
    tool("grep", "Search the project with a regular expression.", {"regex": "Pattern", "glob": "Optional file glob"}),
    tool("list_directory", "List a directory.", {"path": "Directory path"}),
    tool("terminal", "Run a shell command in the project.", {"command": "Command line"}),
    tool("find_path", "Find files by glob.", {"glob": "Glob pattern"}),
    tool("diagnostics", "Compiler and linter errors for a file.", {"path": "File path"}),
    tool("fetch", "Fetch a URL as text.", {"url": "URL"})]
system = ("You are a careful coding agent working in the user's project. Use the tools to read before you "
          "edit, keep changes small, and explain what you changed.\n\nProject notes:\n" + text[:40000])
q = {"A": "Which build options does this project describe for CUDA? Answer briefly, without tools.",
     "B": "Summarise the project notes in two sentences, without tools."}[which]
body = {"model": "x", "temperature": 0, "max_tokens": 300, "tools": tools,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600)); t = r["timings"]; m = r["choices"][0]["message"]
sha = hashlib.sha256(((m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")).encode()).hexdigest()[:12]
print(f"  thread {which}: read {t['prompt_n']} new + {t.get('cache_n', 0)} reused in {t['prompt_ms']/1000:.1f} s, generated {t['predicted_n']} at {t['predicted_per_second']:.2f} t/s [{sha}]")
EOF
}
: > $B/persist.log
echo "=== server 1: thread A, then save the slot"
start; ask A
t0=$(date +%s.%N); curl -s -X POST "localhost:$port/slots/0?action=save" -H 'Content-Type: application/json' -d '{"filename": "preamble.bin"}' | head -c 300; echo
echo "  saved in $(echo "$(date +%s.%N) - $t0" | bc) s, $(du -h $S/preamble.bin | cut -f1)"
stop
echo "=== server 2: restore, then a new thread B"
start
t0=$(date +%s.%N); curl -s -X POST "localhost:$port/slots/0?action=restore" -H 'Content-Type: application/json' -d '{"filename": "preamble.bin"}' | head -c 300; echo
echo "  restored in $(echo "$(date +%s.%N) - $t0" | bc) s"
ask B
stop
echo "=== server 3: no restore, the same thread B (reference)"
start; ask B; stop
grep -h -E "restored context checkpoint|failed to load|forcing full prompt" $B/persist.log | sed 's/^[0-9.]* [A-Z] //' | sort | uniq -c | head -5 | sed 's/^/  /'
[ $was_active = 1 ] && sudo systemctl start llama-inkling
