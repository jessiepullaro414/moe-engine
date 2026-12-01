#!/bin/bash
# Our llama.cpp build with the looped-layer cache fix (~/moe-engine/llama, branch moe-cache-loop) on the Linux PC.
# Compare with bench-q2.sh (q2-cache: 10.1 t/s before the fix) and bench-iq4.sh.
Q2=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
IQ4=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
common="-ub 256 --no-op-offload"
SERVER=ours bash ~/moe-bench/run-inkling.sh q2-cache-fixed  $Q2  $common -cmoe -lm none --moe-cache-mib 1536
SERVER=ours bash ~/moe-bench/run-inkling.sh iq4-cache-fixed $IQ4 $common -cmoe --moe-cache-mib 1100
