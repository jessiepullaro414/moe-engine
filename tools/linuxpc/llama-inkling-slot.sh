#!/bin/bash
# Keeps llama-inkling's slot (the last conversation's cache and its checkpoints, among them the one at the
# end of an agent's system prompt and tools) across restarts. Called by llama-inkling.service:
#   ExecStartPost: llama-inkling-slot.sh restore   (waits for the server, restores if a file exists)
#   ExecStop:      llama-inkling-slot.sh save      (before systemd stops the server)
# A 12.6k-token preamble saves in ~0.6 s (570 MB) and restores in ~0.6 s, instead of ~100-160 s to re-read.
set -u
dir=${2:-/home/base/.local/share/llama-inkling/slots}   # llama-qwen4.service passes its own
url=http://127.0.0.1:8080
file=slot0.bin
case "${1:-}" in
  restore)
    for i in $(seq 1 180); do curl -sf $url/health > /dev/null && break; sleep 1; done
    [ -f $dir/$file ] || exit 0
    curl -s -m 120 -X POST "$url/slots/0?action=restore" -H 'Content-Type: application/json' -d "{\"filename\": \"$file\"}" | head -c 300
    echo
    ;;
  save)
    curl -sf -m 5 $url/health > /dev/null || exit 0
    curl -s -m 120 -X POST "$url/slots/0?action=save" -H 'Content-Type: application/json' -d "{\"filename\": \"$file\"}" | head -c 300
    echo
    ;;
  *) echo "usage: $0 save|restore [slot directory]"; exit 2 ;;
esac
exit 0
