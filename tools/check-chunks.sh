#!/bin/bash
# Forces small prefill chunks (-b 64) to check that moe-trace places rows right across chunks.
set -uo pipefail
T=/root/moe-engine/build-tools/moe-trace
M=/root/moe-engine/models/gpt-oss-20b-MXFP4.gguf
P=/mnt/c/Users/root/Project/moe-engine/benchmarks/check-prompts.jsonl
O=/root/moe-engine/traces/check/chunked
rm -rf $O
$T --prompts $P --out $O -m $M -ngl 99 -ncmoe 10 -fa on -c 4096 -b 64 -ub 64 -n 40 2>$O.log
grep -e '^\[' $O.log
python3 -I - <<'EOF'
import json, numpy as np
for pid in ["check-c-ringbuf", "check-py-fix"]:
    m = json.load(open(f"/root/moe-engine/traces/check/chunked/{pid}.json"))
    a = np.load(f"/root/moe-engine/traces/check/chunked/{pid}.ids.npy")
    b = np.load(f"/root/moe-engine/traces/check/trace/{pid}.ids.npy")
    n = m["n_prompt"]
    same = (np.sort(a[:n], 2) == np.sort(b[:n], 2)).all(2).mean()
    print(pid, "missing", m["missing_ids"], "skipped", m["skipped_ids"], "expected", (n - 1) * 4,
          f"prefill picks same as unchunked: {same:.2%}")
EOF
