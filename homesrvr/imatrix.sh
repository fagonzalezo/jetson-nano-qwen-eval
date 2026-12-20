#!/bin/bash
# On homesrvr (CPU, 6 threads): importance matrix + imatrix-guided Q4_0 / Q4_K_M GGUFs, then copy them to the Jetson.
# Needs the F16 GGUFs from gguf.sh and eval/calib/calibration.txt (eval/calib/make_calibration.py).
# Usage: imatrix.sh <short> [<short> ...]
#   models/imatrix/<short>.imatrix.gguf     llama-imatrix over the whole calibration text: 512-token chunks,
#                                           special tokens parsed, LM head not collected (llama.cpp default)
#   models/gguf/<short>-{Q4_0,Q4_K_M}_imat.gguf
# When a model's files are on the Jetson it writes ~/gc/data/llm/gguf/<short>-imat.ready there
# (jetson/run_imat_all.sh waits for it). JETSON=0 skips the copy.
set -uo pipefail
B=$(cd "$(dirname "$0")/.." && pwd); cd "$B"   # repo root
BIN=vendor/llama.cpp/build-cpu/bin
CAL=eval/calib/calibration.txt
export OMP_NUM_THREADS=6
mkdir -p models/imatrix logs
for S in "$@"; do
  F=models/gguf/$S-F16.gguf; M=models/imatrix/$S.imatrix.gguf
  [ -f $F ] || { echo "=== $S: no $F"; continue; }
  echo "=== $S imatrix $(date -Is)"
  [ -f $M ] || $BIN/llama-imatrix -m $F -f $CAL --parse-special -c 512 -b 512 -t 6 --no-ppl -o $M > logs/$S-imatrix.log 2>&1 \
    || { echo "  imatrix FAILED"; tail -5 logs/$S-imatrix.log; continue; }
  for T in Q4_0 Q4_K_M; do
    O=models/gguf/$S-${T}_imat.gguf
    [ -f $O ] || $BIN/llama-quantize --imatrix $M $F $O $T 6 > logs/$S-quant-${T}_imat.log 2>&1 \
      || { echo "  quantize $T FAILED"; tail -3 logs/$S-quant-${T}_imat.log; continue 2; }
  done
  ls -la models/gguf/$S-*_imat.gguf | awk '{printf "  %s %.3f GB\n", $9, $5/1e9}'
  if [ "${JETSON:-1}" = 1 ]; then
    rsync -a models/gguf/$S-Q4_0_imat.gguf models/gguf/$S-Q4_K_M_imat.gguf jetson:gc/data/llm/gguf/ \
      && ssh jetson "touch ~/gc/data/llm/gguf/$S-imat.ready" && echo "  on the Jetson $(date -Is)"
  fi
done
echo "=== IMATRIX DONE $(date -Is)"
