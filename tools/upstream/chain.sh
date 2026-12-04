#!/bin/bash
H=/mnt/c/Users/root/Project/moe-engine/tools/upstream; O=/root/moe-engine/bench/up
until grep -q BIAS-AB-DONE $O/bias-ab.out; do sleep 10; done
for x in bias-ot loop-ab copies-ab anchor-ab prefetch-cold; do
  bash $H/$x.sh > $O/$x.out 2>&1
done
echo CHAIN-DONE > $O/chain.done
