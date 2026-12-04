#!/bin/bash
# the same generation on master with the expert biases forced onto the GPU by -ot (what up/moe-cache-bias does itself), to compare outputs
set -uo pipefail
H=$(dirname "$0"); U=/root/moe-engine/up-bin; M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
bash $H/trace-run.sh $U/base bias-ot-base $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -ot 'blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0' -cmoe -lm none --moe-cache-mib 4854 | head -1
bash $H/trace-run.sh $U/base bias-nocache-base $M -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -cmoe -lm none | head -1
echo BIAS-OT-DONE
