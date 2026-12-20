#!/bin/bash
# On gamma (1 GPU, 16 threads): BF16 reference answers for the quality check.
# Same torch/transformers as the Edge-LLM export (2.14.0+cu126, 5.17.0). Resumable per output file.
# Run in tmux:  CUDA_VISIBLE_DEVICES=0 bash baseline.sh > baseline.log 2>&1
set -uo pipefail
B=~/llm-bench-baseline; UV=~/.local/bin/uv; cd $B
export HF_HOME=$B/hf OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
[ -d venv ] || $UV venv -q -p 3.12 venv
$UV pip install -q --python venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
$UV pip install -q --python venv/bin/python transformers==5.17.0 accelerate huggingface_hub
venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, torch.cuda.get_device_name(0), '| transformers', transformers.__version__)"
mkdir -p ckpt out
while read -r S REPO REV; do
  case $S in qwen3.5-*) ;; *) continue;; esac
  venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" $REPO $REV ckpt/$S > /dev/null 2>&1 || { echo "$S download FAILED"; continue; }
  for T in mmlu gsm8k; do
    O=out/${S}__bf16__$T.json; [ -f $O ] && continue
    case $T in mmlu) N=16;; gsm8k) N=512;; esac
    echo "=== $S $T $(date -Is)"
    venv/bin/python baseline.py ckpt/$S eval/$T.jsonl $N $O.tmp && mv $O.tmp $O || echo "$S $T FAILED"
  done
done < models.tsv
echo "BASELINE_DONE $(date -Is)"
