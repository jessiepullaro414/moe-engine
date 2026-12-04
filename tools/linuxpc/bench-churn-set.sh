#!/bin/bash
# A set of LONG=1 bench-churn.sh runs, one fresh server each, in the order given (phase 16):
#   bash bench-churn-set.sh NAME:KIND[:ENV=VAL,ENV=VAL...] ...
# KIND is base (looped layer 6 on the GPU) or cache (--moe-cache-mib 547 --moe-cache-cpu-share 0.99).
# Each run also records peak VRAM (nvidia-smi every 0.5 s), the timing build's "sched profile" lines
# (with GGML_SCHED_PROFILE=1 and EXTRA=-lv 4) and the MoE cache's statistics. Output appended to
# ~/moe-bench/churn-set-$TAG.out. CTX (default 40960) and BIN (default the service's build) pass through.
#   e.g. bash bench-churn-set.sh base-1:base cache-1:cache cache-2:cache base-2:base
#        BIN=~/src-exp/llama.cpp/build/bin bash bench-churn-set.sh "cacheprof:cache:GGML_SCHED_PROFILE=1,EXTRA=-lv 4"
B=~/moe-bench; cd $B
out=$B/churn-set-${TAG:-1}.out
exec >> $out 2>&1
for spec in "$@"; do
  IFS=: read -r name kind envs <<< "$spec"
  free -m | sed -n 2p
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $B/churn-vram-$name.txt & smi=$!
  envargs=(); [ -n "$envs" ] && IFS=, read -ra envargs <<< "$envs"
  echo "--- $name ($kind) env: ${envargs[*]}"
  cache=(); [ "$kind" = cache ] && cache=(CACHE=547:0.99)
  env "${envargs[@]}" "${cache[@]}" CTX=${CTX:-40960} LONG=1 BIN=${BIN:-$HOME/src/llama.cpp/build/bin} bash bench-churn.sh $name
  kill $smi; echo "peak VRAM $(sort -n $B/churn-vram-$name.txt | tail -1) MiB"
  grep -o 'sched profile:.*' $B/churn-$name.log | grep -v '(0.0[0-9] GB)' | sed -E 's/ ?[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ I //g; s/^/  /'
  grep -h 'llama_moe_cache' $B/churn-$name.log | sed 's/^[0-9.]* //; s/^/  /'
done
echo DONE
