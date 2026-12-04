#!/bin/bash
# Fetches Qwen4-35B-A3B UD-Q2_K_XL (unsloth; two files, 27.7 GB: the model and its n-gram table) into
# ~/models/qwen4-35b-a3b and checks the SHA-256s. Resumes a partial download.
#   nohup bash get-qwen4.sh > ~/moe-bench/get-qwen4.log 2>&1 &
# The check reads the files with direct I/O so it does not push a running model out of the page cache.
set -uo pipefail
D=~/models/qwen4-35b-a3b
U=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL
mkdir -p $D && cd $D
ok=1
while read -r sha f; do
  if [ ! -f "$f" ]; then
    echo "$(date +%T) fetching $f"
    curl -sS -L --fail --retry 30 --retry-delay 10 --retry-all-errors -C - -o "$f.part" "$U/$f" && mv "$f.part" "$f"
  fi
  if [ -f "$f" ]; then
    got=$(dd if="$f" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1)
    if [ "$got" = "$sha" ]; then echo "$(date +%T) $f sha256 ok"; else echo "$(date +%T) $f sha256 MISMATCH $got"; ok=0; fi
  else
    echo "$(date +%T) $f download failed"; ok=0
  fi
done <<'EOF'
3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf
EOF
ls -la $D
[ $ok = 1 ] && echo "DONE ok" || echo "DONE with errors"
