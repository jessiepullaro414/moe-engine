#!/bin/bash
# Compiles one tree's ggml-cuda/inkling2.cu with the exact command of another, already configured, build (for a quick SASS
# look before the full build), then prints the kernel summary of sass.sh.
#   bash compile-one.sh CONFIGURED_TREE SOURCE_TREE OUTDIR
set -uo pipefail
cfg=$1; src=$2; out=$3; mkdir -p $out
H=$(dirname "$(readlink -f "$0")")
cmd=$(python3 -I -c "
import json,sys
for e in json.load(open('$cfg/build-cuda/compile_commands.json')):
    if e['file'].endswith('ggml-cuda/inkling2.cu'):
        print(e['directory'] + '\t' + e['command']); break")
dir=${cmd%%$'\t'*}; c=${cmd#*$'\t'}
c=${c//$cfg\/ggml\/src\/ggml-cuda\/inkling2.cu/$src\/ggml\/src\/ggml-cuda\/inkling2.cu}
c=$(echo "$c" | sed -E "s# -o [^ ]+# -o $out/inkling2.cu.o#; s# -MF [^ ]+##; s# -MD##")
c=$(echo "$c" | sed -E "s#-I$cfg/ggml/src/ggml-cuda/\.\.#-I$src/ggml/src#g")
cd "$dir" && eval "$c" || exit 1
/usr/local/cuda/bin/cuobjdump -sass $out/inkling2.cu.o > $out/all.sass
awk -v d=$out '/Function : /{f=$3; gsub(/[^A-Za-z0-9_]/,"_",f); fn=d"/"substr(f,1,80)".sass"} fn{print > fn}' $out/all.sass
for f in $out/*depth_mix* $out/*loop_ctrl*; do
  printf '%-90s lines %5d  LDG %3d  STG %3d  BRA %3d  SHFL %3d\n' "$(basename $f)" "$(wc -l < $f)" \
    "$(grep -c 'LDG' $f)" "$(grep -c 'STG' $f)" "$(grep -c 'BRA' $f)" "$(grep -c 'SHFL' $f)"
done
/usr/local/cuda/bin/cuobjdump -res-usage $out/inkling2.cu.o 2>/dev/null | grep -A1 -E 'depth_mix|loop_ctrl' | grep -o 'REG:[0-9]*\|Function [^ :]*' | paste - -
