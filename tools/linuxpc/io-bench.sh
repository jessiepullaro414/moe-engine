#!/bin/bash
# Where prompt reading's expert copies can come from, and how fast, on the target laptop:
# PCIe (pinned vs pageable host memory), the page cache, the NVMe raw and through LUKS (dm-crypt).
# Stops llama-inkling.service meanwhile. Needs passwordless sudo. Prints no key material.
set -uo pipefail
B=~/moe-bench
F=~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
was_active=0
if systemctl is-active -q llama-inkling; then was_active=1; sudo systemctl stop llama-inkling; fi
gbps() { awk -v b="$1" -v s="$2" 'BEGIN { printf "%.2f GB/s", b / s / 1e9 }'; }
timed_read() {  # label, dd args...
  local label=$1; shift
  local t0=$(date +%s.%N)
  local bytes=$("$@" 2>&1 | awk '/bytes/ {print $1}' | tail -1)
  local t1=$(date +%s.%N)
  printf "  %-58s %s\n" "$label" "$(gbps $bytes $(echo "$t1 - $t0" | bc))"
}
echo "=== PCIe, 256 MiB blocks"
$B/pcie-bench 268435456 10 | grep -v -E 'zero-copy|latency|VRAM' | sed 's/^/  /'
echo "=== storage (4 GiB each)"
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
timed_read "model file, cold, through LUKS + page cache (as mmap faults)" dd if=$F of=/dev/null bs=16M count=256
timed_read "model file, warm, from the page cache" dd if=$F of=/dev/null bs=16M count=256
timed_read "LUKS device, direct I/O (decrypt, no page cache)" sudo dd if=/dev/mapper/cryptdata of=/dev/null bs=16M count=256 skip=2000 iflag=direct
timed_read "raw NVMe, direct I/O (no decryption)" sudo dd if=/dev/nvme0n1 of=/dev/null bs=16M count=256 skip=2000 iflag=direct
echo "=== dm-crypt"
sudo cryptsetup status cryptdata | grep -E 'type|cipher|keysize|flags|sector' | sed 's/^ */  /'
cryptsetup benchmark -c aes-xts-plain64 -s 512 2>/dev/null | tail -1 | sed 's/^ */  /'
echo "  read_ahead_kb: dm $(cat /sys/block/$(basename $(readlink -f /dev/mapper/cryptdata))/queue/read_ahead_kb), nvme $(cat /sys/block/nvme0n1/queue/read_ahead_kb)"
[ $was_active = 1 ] && sudo systemctl start llama-inkling
