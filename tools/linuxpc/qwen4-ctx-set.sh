#!/bin/bash
# Which Qwen4 placement holds 81,920 tokens of context (so Zed's auto-compaction, which needs a window of
# 80,000 or more, can run) and what it costs. Stops llama-qwen4 for the runs, takes ~/moe-bench/agent.lock,
# starts the service again at the end. Each line: NAME, then extra llama-server args.
#   nohup bash qwen4-ctx-set.sh > ~/moe-bench/qwen4/ctx-set.out 2>&1 &
set -uo pipefail
B=~/moe-bench
[ -e $B/agent.lock ] && { echo "locked: $(cat $B/agent.lock)"; exit 1; }
echo "qwen4 context set $(date)" > $B/agent.lock
was=$(systemctl is-active llama-qwen4)
sudo systemctl stop llama-qwen4
run() {
  name=$1; shift
  BIN=~/src-master/m3/build/bin CTX=81920 SIZES=12000,76000 LONGGEN=74000 bash $B/bench-qwen4.sh $name \
    -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 "$@"
}
run c82-ub1024 -b 2048 -ub 1024
run c82-ub512 -b 2048 -ub 512
run c82-ub512-down0 -b 2048 -ub 512 -ot 'blk\.(0)\.ffn_down_exps\.weight=CUDA0'
rm -f $B/agent.lock
[ "$was" = active ] && bash $B/llm-switch.sh qwen4 | tail -1
echo SET DONE
