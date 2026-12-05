#!/bin/bash
# Runs Qwen4-35B-A3B UD-Q2_K_XL on the laptop with a llama.cpp master build (build-master.sh) and the
# 7 coding prompts. The experts stay in host memory (-cmoe), the n-gram table is read from the SSD row by row.
#   bash bench-qwen4.sh NAME [llama-server args...]
# Extra -ot entries go before -cmoe, so experts named there win. Master uses only the last -ot given, so an
# extra one replaces the per_layer_token_embd=CPU below; with --lazy-mode on that changes nothing we measured.
# The caller stops the service and holds ~/moe-bench/agent.lock. Results: ~/moe-bench/qwen4/NAME.*
# BIN= build's bin directory, CTX= context (8192), PASSES= bench passes (2, the last is the number),
# SIZES=4096,12000 adds prompt-reading runs, LONGGEN=34000 generation at that context,
# DROP=1 drops the page cache first, TOK= tokens per answer (512), KEEP=1 leaves the server running.
# THREADS=5 adds two agent threads sharing a 12k-token preamble (bench_threads_client.py), 5 turns in the
# first before the second starts, and prints what the server did with its context checkpoints.
set -uo pipefail
name=$1; shift
B=~/moe-bench/qwen4; mkdir -p $B
BIN=${BIN:-~/src-master/plain/build/bin}
M=${MODEL:-~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf}
port=${PORT:-8093}
[ "${DROP:-0}" = 1 ] && sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
cd $BIN
./llama-server -m $M --alias qwen4 --port $port --host 127.0.0.1 -ngl 99 -fa on -c ${CTX:-8192} -np 1 \
  --load-mode mmap --lazy-mode on -lv 4 -ot 'per_layer_token_embd=CPU' "$@" -cmoe > $B/$name.log 2>&1 &
pid=$!
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $B/$name.vram &
nv=$!
t0=$(date +%s)
for i in $(seq 1 900); do
  curl -sf -m 2 localhost:$port/health > /dev/null && break
  kill -0 $pid 2> /dev/null || break
  sleep 1
done
if ! curl -sf -m 2 localhost:$port/health > /dev/null; then
  echo "$name: server did not start"; grep -i -E "error|fail|alloc|out of memory" $B/$name.log | tail -8; tail -4 $B/$name.log
  kill $nv 2> /dev/null; kill $pid 2> /dev/null; exit 1
fi
echo "=== $name: $* (ready in $(( $(date +%s) - t0 )) s)"
flt0=$(awk '{print $12}' /proc/$pid/stat)
for p in $(seq 1 ${PASSES:-2}); do
  python3 ~/moe-bench/bench_client.py $port ~/moe-bench/bench-prompts.jsonl $B/$name.p$p.json ${TOK:-512}
done
if [ -n "${SIZES:-}" ]; then   # prompt reading: each size read twice, cache off (the second read is the number)
  python3 ~/moe-bench/bench_prefill_client.py $port ${SRC:-~/moe-bench/long-source.cpp} $B/$name.prefill.json $SIZES 2
fi
if [ -n "${LONGGEN:-}" ]; then # generation with LONGGEN tokens already in the context, 3 runs of 300 tokens
  python3 ~/moe-bench/bench_longgen_client.py $port ${SRC:-~/moe-bench/long-source.cpp} $B/$name.longgen.json $LONGGEN 3 300
fi
if [ -n "${THREADS:-}" ]; then
  python3 -I ~/moe-bench/bench_threads_client.py $port ~/moe-bench/preamble-source.md $B/$name.threads.json $THREADS | grep -v answer
  grep -h -o -E 'forcing full prompt re-processing|restored context checkpoint \(pos_min = [0-9]+|created context checkpoint [0-9]+ of [0-9]+ \(pos_min = [0-9]+[^)]*, anchor' $B/$name.log | sed -E 's/pos_min = ([0-9]+).*anchor/pos_min = \1, anchor/' | sort | uniq -c | sed 's/^/  /'
fi
flt1=$(awk '{print $12}' /proc/$pid/stat)
echo "  major faults during the passes: $((flt1 - flt0)); peak RSS $(grep VmHWM /proc/$pid/status | awk '{printf "%.2f GiB", $2/1024/1024}'); MemAvailable $(awk '/MemAvailable/{printf "%d MiB", $2/1024}' /proc/meminfo); peak VRAM $(sort -n $B/$name.vram | tail -1) MiB"
grep -h -E "sched_reserve: +CUDA0|sched_reserve: +CPU|load_tensors: +(CUDA0|CPU)|offloaded|n_ctx_seq|kv_unified|compute buffer|model buffer size|KV buffer|context size" $B/$name.log | sed 's/^.*\] //; s/^[0-9.]* [A-Z] //' | sort -u | head -24 | sed 's/^/  /'
kill $nv 2> /dev/null
if [ "${KEEP:-0}" = 1 ]; then echo "  server left running, pid $pid, port $port"; else kill $pid; wait $pid 2> /dev/null; fi
