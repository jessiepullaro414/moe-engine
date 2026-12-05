#!/bin/bash
# Which model the laptop serves on port 8080. Only one fits in memory, so starting one stops the other
# (llama-qwen4.service has Conflicts=llama-inkling.service). Each keeps its own saved slot.
#   llm-switch.sh              what is running, what starts at boot
#   llm-switch.sh qwen4        switch now (about 20 s; the next boot still starts the same model as before)
#   llm-switch.sh inkling
#   llm-switch.sh qwen4 boot   switch now and make it the one that starts at boot
set -u
case "${1:-}" in
  qwen4) on=llama-qwen4; off=llama-inkling ;;
  inkling) on=llama-inkling; off=llama-qwen4 ;;
  "")
    for u in llama-inkling llama-qwen4; do
      echo "$u: $(systemctl is-active $u), at boot: $(systemctl is-enabled $u 2> /dev/null)"
    done
    curl -s -m 3 localhost:8080/v1/models | grep -o '"id":"[^"]*"' | head -1
    exit 0 ;;
  *) echo "usage: $0 [qwen4|inkling] [boot]"; exit 2 ;;
esac
[ -e ~/moe-bench/agent.lock ] && echo "note: a test job holds ~/moe-bench/agent.lock: $(cat ~/moe-bench/agent.lock)"
t0=$(date +%s)
sudo systemctl start $on || { echo "$on did not start"; systemctl status $on --no-pager | tail -5; exit 1; }
if [ "${2:-}" = boot ]; then sudo systemctl disable -q $off; sudo systemctl enable -q $on; fi
for i in $(seq 1 300); do curl -sf -m 2 localhost:8080/health > /dev/null && break; sleep 1; done
echo "$on is $(systemctl is-active $on) after $(( $(date +%s) - t0 )) s; $off is $(systemctl is-active $off)"
echo "at boot: $(systemctl is-enabled llama-inkling 2> /dev/null | sed 's/^/inkling /'), $(systemctl is-enabled llama-qwen4 2> /dev/null | sed 's/^/qwen4 /')"
