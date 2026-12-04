#!/bin/bash
# The whole phase 17 check after a change of the new tree: rebuild it, op-level checks, kernel profile A B B A, the
# bit-for-bit generation comparison, and the generation speed A B B A. Results in /root/moe-engine/bench/kernels.
#   bash run-all.sh
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); O=/root/moe-engine/bench/kernels
bash $H/setup.sh new
echo "##### verify-ops";      bash $H/verify-ops.sh
echo "##### profile-ab";      bash $H/profile-ab.sh 2 64 | tail -9
echo "##### compare-logits";  bash $H/compare-logits.sh 512
echo "##### ab-tps depth 0";  bash $H/ab-tps.sh 2 0
echo "##### ab-tps depth 4096"; bash $H/ab-tps.sh 1 4096
echo RUN-ALL-DONE
