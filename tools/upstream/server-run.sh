#!/bin/bash
# Starts llama-server from BINDIR, runs a client against it, stops it. Prints the allocation lines of the log.
#   bash server-run.sh BINDIR NAME MODEL CLIENT-COMMAND... -- llama-server args...
# @PORT@ in the client command is replaced by the port. Env: PORT (default 8191).
set -uo pipefail
bin=$1; name=$2; model=$3; shift 3
client=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do client+=("$1"); shift; done; shift
port=${PORT:-8191}; O=/root/moe-engine/bench/up; mkdir -p $O
LD_LIBRARY_PATH=$bin $bin/llama-server -m "$model" --port $port --host 127.0.0.1 -lv 4 "$@" > $O/$name.log 2>&1 &
pid=$!
for i in $(seq 1 600); do curl -sf localhost:$port/health > /dev/null && break; kill -0 $pid 2>/dev/null || { echo "server exited"; tail -5 $O/$name.log; exit 1; }; sleep 1; done
echo "=== $name"
grep -h -E 'compute buffer size|KV buffer size|graph splits' $O/$name.log | sed 's/^[0-9.]* [A-Z] //' | sort -u | sed 's/^/  /'
echo "  VRAM used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
[ ${#client[@]} -gt 0 ] && "${client[@]//@PORT@/$port}" 2>&1 | sed 's/^/  /'
kill $pid 2>/dev/null
for i in $(seq 1 20); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
exit 0
