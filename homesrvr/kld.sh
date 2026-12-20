#!/bin/bash
# On homesrvr (CPU, 6 threads): how far each 4-bit GGUF's next-token probabilities are from the F16 model's.
# Text: WikiText-2 test split (not in the calibration text, which uses the train split), first 40 chunks of
# 512 tokens; llama-perplexity scores the second half of each chunk (10,240 tokens).
# Reports per GGUF: mean KL divergence from F16, how often the top token matches F16, perplexity.
# Usage: kld.sh <short> [<short> ...]   -> logs/kld/<short>-<variant>.log ; results/kld.csv via results/kld.py
set -uo pipefail
B=$(cd "$(dirname "$0")/.." && pwd); cd "$B"   # repo root
BIN=vendor/llama.cpp/build-cpu/bin
W=models/kld; mkdir -p $W logs/kld
export OMP_NUM_THREADS=6
TXT=$W/wiki.test.raw
[ -f $TXT ] || HF_HOME=$B/models/hf-cache venv-gguf/bin/python -c "
from datasets import load_dataset
open('$TXT', 'w').write(''.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text']))"
for S in "$@"; do
  BASE=$W/$S-F16.kld
  echo "=== $S F16 reference $(date -Is)"
  [ -f $BASE ] || $BIN/llama-perplexity -m models/gguf/$S-F16.gguf -f $TXT -c 512 -b 512 --chunks 40 -t 6 \
      --kl-divergence-base $BASE > logs/kld/$S-F16.log 2>&1 || { echo "  base FAILED"; continue; }
  for V in Q4_0 Q4_0_imat Q4_K_M Q4_K_M_imat; do
    L=logs/kld/$S-$V.log
    grep -q "Mean    KLD" $L 2>/dev/null && continue
    echo "  $V $(date -Is)"
    $BIN/llama-perplexity -m models/gguf/$S-$V.gguf -c 512 -b 512 --chunks 40 -t 6 \
      --kl-divergence-base $BASE --kl-divergence > $L 2>&1 || echo "  $V FAILED"
  done
  rm -f $BASE                                   # ~5 GB each; rebuilt if needed
done
echo "=== KLD DONE $(date -Is)"
