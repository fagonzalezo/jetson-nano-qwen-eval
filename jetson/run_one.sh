#!/bin/bash
# Host side (Jetson): run one benchmark step in a gc-llm container while sampling
# tegrastats (RAM, GPU load, temperatures, VDD_IN power) every 200 ms.
#   run_one.sh <label> <command run inside the container...>
# Results: ~/gc/runs/llm-bench/out/runs/<label>/{stdout.txt,stderr.txt,exit_code,
#          tegrastats.log,t_start,t_end,cmd.txt}
# Skips a label whose exit_code is already 0 (rerun by deleting the directory).
set -uo pipefail
LABEL=$1; shift
OUT=$HOME/gc/runs/llm-bench/out/runs/$LABEL
if [ -f "$OUT/exit_code" ] && [ "$(cat "$OUT/exit_code")" = 0 ]; then
  echo "[$LABEL] done before, skipping"; exit 0
fi
rm -rf "$OUT"; mkdir -p "$OUT"
printf '%q ' "$@" > "$OUT/cmd.txt"; echo >> "$OUT/cmd.txt"

# Never share the GPU: refuse if another gc-* container is running.
if docker ps --format '{{.Names}}' | grep -q '^gc-'; then
  echo "[$LABEL] another gc-* container is running; refusing"; echo 99 > "$OUT/exit_code"; exit 99
fi
# Cool down: wait (max 90 s) until the hottest sensor is below 63 C (this board idles at 57-61 C).
for _ in $(seq 45); do
  t=$(cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
  [ "${t:-0}" -lt 63000 ] && break; sleep 2
done

tegrastats --interval 200 --logfile "$OUT/tegrastats.log" &
TP=$!
sleep 1                                     # a few idle samples as the baseline
date +%s.%N > "$OUT/t_start"
"$HOME/gc/llm/gcllm" "b-$LABEL" "$@" > "$OUT/stdout.txt" 2> "$OUT/stderr.txt"
RC=$?
date +%s.%N > "$OUT/t_end"
sleep 0.5
kill "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
echo $RC > "$OUT/exit_code"
echo "[$LABEL] exit=$RC $(awk -v a="$(cat "$OUT/t_start")" -v b="$(cat "$OUT/t_end")" 'BEGIN{printf "%.0fs", b-a}')"
exit $RC
