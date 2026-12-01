#!/bin/bash
# Inkling 2 Mini UD-Q2_K_XL (9.1 GB, fits in RAM) on the Linux PC: CPU experts, the GPU expert cache, the layer split.
# --no-op-offload: prompt-time expert work stays on the CPU, else the compute buffer needs 4.5-5 GB of VRAM.
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
common="-ub 256 --no-op-offload"
bash ~/moe-bench/run-inkling.sh q2-cpu     $M $common -cmoe -lm none
bash ~/moe-bench/run-inkling.sh q2-cache   $M $common -cmoe -lm none --moe-cache-mib 1536
bash ~/moe-bench/run-inkling.sh q2-ncmoe20 $M $common -ncmoe 20 -lm none
