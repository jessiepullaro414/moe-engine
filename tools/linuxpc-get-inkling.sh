#!/bin/bash
# Downloads Inkling 2 Mini GGUFs (unsloth, Apache-2.0) to ~/models/inkling-2-mini on the Linux PC and checks SHA-256.
# Runs on the Linux PC (piped over SSH, started with nohup). Log: ~/models/inkling-2-mini/download.log
set -uo pipefail
D=~/models/inkling-2-mini
mkdir -p $D && cd $D
get() {  # file sha256
  local f=$1 want=$2
  local start=$(date +%s)
  curl -sS -L -C - --retry 10 --retry-delay 10 -o "$f" "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$f"
  echo "$f: $(stat -c %s "$f") bytes in $(( $(date +%s) - start )) s"
  local got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] && echo "$f: sha256 OK" || echo "$f: sha256 MISMATCH $got"
}
get Inkling-2-Mini-UD-Q2_K_XL.gguf b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1
get Inkling-2-Mini-UD-IQ4_XS.gguf  374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163
echo DONE
