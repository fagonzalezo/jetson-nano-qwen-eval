#!/bin/bash
# On homesrvr: download the pinned HF checkpoints and make llama.cpp GGUFs
# (F16 -> Q4_K_M, Q4_0) with llama.cpp 8f3abef, the commit built on the Jetson.
set -uo pipefail
B=$(cd "$(dirname "$0")/.." && pwd); cd "$B"   # repo root
. venv-gguf/bin/activate
export OMP_NUM_THREADS=6 HF_HOME=$B/models/hf-cache
Q=vendor/llama.cpp/build-cpu/bin/llama-quantize
mkdir -p models/hf models/gguf logs
for S in "$@"; do
  read -r _ REPO REV < <(grep -P "^$S\t" models.tsv)
  echo "=== $S ($REPO@$REV) $(date -Is)"
  [ -f models/hf/$S/config.json ] || hf download "$REPO" --revision "$REV" --local-dir models/hf/$S > logs/$S-download.log 2>&1 || { echo "  download FAILED"; continue; }
  F=models/gguf/$S-F16.gguf
  [ -f $F ] || python vendor/llama.cpp/convert_hf_to_gguf.py models/hf/$S --outtype f16 --outfile $F > logs/$S-convert.log 2>&1 || { echo "  convert FAILED"; tail -5 logs/$S-convert.log; continue; }
  for T in Q4_K_M Q4_0; do
    O=models/gguf/$S-$T.gguf
    [ -f $O ] || $Q $F $O $T 6 > logs/$S-quant-$T.log 2>&1 || { echo "  quantize $T FAILED"; tail -3 logs/$S-quant-$T.log; }
  done
  ls -la models/gguf/$S-* | awk '{printf "  %s %.2f GB\n", $9, $5/1e9}'
done
echo "=== ALL DONE $(date -Is)"
