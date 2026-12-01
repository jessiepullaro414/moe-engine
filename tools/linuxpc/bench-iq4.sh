#!/bin/bash
# Inkling 2 Mini on the Linux PC, round 2: the experts of looped layers (stored layers 6-17 run 3 times a token)
# on the GPU, the rest in RAM. -ot must come before -cmoe (the first matching override wins).
# IQ4_XS (15.7 GB) is larger than the 14 GiB of RAM: no -lm none, its experts stay memory-mapped from the NVMe.
Q2=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
IQ4=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
common="-ub 256 --no-op-offload"
exps='ffn_(gate_up|down)_exps\.(weight|scale)'
bash ~/moe-bench/run-inkling.sh q2-loop5     $Q2  $common -ot "blk\.(6|8|12|13|14)\.$exps=CUDA0" -cmoe -lm none
bash ~/moe-bench/run-inkling.sh iq4-mmap-cpu $IQ4 $common -cmoe
bash ~/moe-bench/run-inkling.sh iq4-loop2    $IQ4 $common -ot "blk\.(6|7)\.$exps=CUDA0" -cmoe
