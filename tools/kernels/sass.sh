#!/bin/bash
# SASS of the Inkling 2 kernels of a built tree, one file per kernel, and a count of global loads and branches in each.
#   bash sass.sh TREE OUTDIR
set -uo pipefail
tree=$1; out=$2; mkdir -p $out
obj=$(find $tree/build-cuda -name 'inkling2.cu.o' | head -1)
/usr/local/cuda/bin/cuobjdump -sass "$obj" > $out/all.sass
awk -v d=$out '/Function : /{f=$3; gsub(/[^A-Za-z0-9_]/,"_",f); fn=d"/"substr(f,1,80)".sass"} fn{print > fn}' $out/all.sass
for f in $out/*.sass; do
  [ "$f" = $out/all.sass ] && continue
  printf '%-90s lines %5d  LDG %3d  STG %3d  BRA %3d  SHFL %3d\n' "$(basename $f)" "$(wc -l < $f)" \
    "$(grep -c 'LDG' $f)" "$(grep -c 'STG' $f)" "$(grep -c 'BRA' $f)" "$(grep -c 'SHFL' $f)"
done
