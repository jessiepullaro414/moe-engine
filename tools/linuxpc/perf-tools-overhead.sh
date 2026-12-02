#!/bin/bash
# Where the CPU time goes while the service generates, with and without tool definitions: perf
# samples the running llama-inkling server (its own user, no root) during one 400-token request.
#   bash perf-tools-overhead.sh
set -uo pipefail
B=~/moe-bench
pid=$(systemctl show llama-inkling -p MainPID --value)
for mode in notools tools; do
  python3 - $mode > $B/perf-$mode.req <<'EOF'
import json, sys
tools = [{"type": "function", "function": {"name": n, "description": "Tool " + n, "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    for n in ("read_file", "edit_file", "grep", "list_directory", "terminal", "find_path", "diagnostics", "fetch")]
body = {"model": "x", "temperature": 0, "max_tokens": 400, "messages": [{"role": "user",
        "content": "Write a C function that reverses a singly linked list, with a short comment on each line. Do not use tools."}]}
if sys.argv[1] == "tools":
    body["tools"] = tools
print(json.dumps(body))
EOF
  # warm the prompt so the profile is generation only
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d @$B/perf-$mode.req > /dev/null
  perf record -q -F 499 -g -p $pid -o $B/perf-$mode.data -- sleep 26 > /dev/null 2>&1 &
  rec=$!
  sleep 1
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d @$B/perf-$mode.req \
    | python3 -c "import json,sys; t=json.load(sys.stdin)['timings']; print(f'=== $mode: {t[\"predicted_n\"]} tokens at {t[\"predicted_per_second\"]:.2f} t/s')"
  wait $rec
  perf report -q -i $B/perf-$mode.data --no-children --sort dso,symbol --percent-limit 1.5 --stdio 2>/dev/null \
    | grep -E '^ +[0-9]' | head -16 | cut -c1-150
done
