#!/bin/bash
# The phase 15 set for one llama.cpp build, as phase 15 ran it (each part a fresh server, the service
# stopped meanwhile and started again at the end):
#   BIN=~/src-master/m3/build/bin bash bench-build-set.sh TAG [parts]
# parts (default all): pf (prompt reading 4k/12k/38k + the 7-prompt generation benchmark, two passes),
# thr (bench-threads.sh, 8 turns), churn, churnL (LONG=1), lg (bench-longgen.sh).
# Output goes to stdout; the per-part logs are ~/moe-bench/{pfs,thr,churn,longgen}-TAG-*.
# Extra flags for every part's server: XARGS="..." (e.g. --no-op-offload); SIZES= for pf; RUNS= for lg.
cd ~/moe-bench
export BIN=${BIN:-$HOME/src/llama.cpp/build/bin} CTX=40960
tag=$1; shift
parts=${*:-pf thr churn churnL lg}
was_active=0; systemctl is-active -q llama-inkling && { was_active=1; sudo systemctl stop llama-inkling; }
for p in $parts; do
  echo "##### $p $tag $(date)"
  case $p in
    pf) SIZES=${SIZES:-4096,12000,38000} GENREPS=2 SRC=~/moe-bench/long-source.cpp GGML_OP_OFFLOAD_MIN_BATCH=192 \
          bash bench-prefill-server.sh $tag-pf -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -ctxcp 3 \
          -ot 'blk\.(6)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0' -cmoe ${XARGS:-} ;;
    thr) ATURNS=8 bash bench-threads.sh $tag-thr --cache-ram 0 -ctxcp 3 ${XARGS:-} ;;
    churn) EXTRA="${XARGS:-}" bash bench-churn.sh $tag-churn ;;
    churnL) LONG=1 EXTRA="${XARGS:-}" bash bench-churn.sh $tag-churnL ;;
    lg) EXTRA="${XARGS:-}" bash bench-longgen.sh $tag-lg ;;
  esac
done
[ $was_active = 1 ] && sudo systemctl start llama-inkling
echo "##### DONE $tag $(date)"
