#!/bin/bash
# On gamma: download pinned HF checkpoints, INT4-AWQ quantize (Edge-LLM/ModelOpt),
# export ONNX for Jetson Orin (sm_87, externalized INT4 FFN weights), plus FP16
# exports for the small models. Usage: export.sh <short> [<short> ...]
# Shorts and revisions come from models.tsv. Continues past a failed model.
set -uo pipefail
B=~/llm-bench; cd $B
. venv-edgellm/bin/activate
# pyarrow 26 jemalloc background thread segfaults on gamma (gdb: jemalloc_bg_thd in libarrow)
export JE_ARROW_MALLOC_CONF=background_thread:false
export HF_HOME=$B/hf-cache OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTHONUNBUFFERED=1
FP16_MODELS=" qwen3-0.6b qwen3-1.7b qwen3.5-0.8b qwen3.5-2b "
# LMH4=1: NVIDIA's benchmark recipe, LM head also INT4 AWQ -> variant int4awq-h4 (no FP16 export)
V=int4awq; QX=()
if [ "${LMH4:-0}" = 1 ]; then V=int4awq-h4; QX=(--lm-head-quantization int4_awq); FP16_MODELS=""; fi
for S in "$@"; do
  read -r _ REPO REV < <(grep -P "^$S\t" models.tsv)
  [ -n "${REPO:-}" ] || { echo "unknown model $S"; continue; }
  EXTRA=(); [[ $S == qwen3.5-* ]] && EXTRA=(--skip-visual)
  L=logs/$S; mkdir -p $L ckpt quant onnx
  echo "=== $S ($REPO@$REV) $(date -Is)"
  if true; then   # snapshot_download resumes/verifies; cheap when complete
    python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" "$REPO" "$REV" ckpt/$S > $L/download.log 2>&1 || { echo "  download FAILED"; tail -3 $L/download.log; continue; }
  fi
  if [ ! -f onnx/$S-$V/llm/config.json ]; then
    t0=$(date +%s)
    trtedge quantize llm --model-dir ckpt/$S --output-dir quant/$S-$V --quantization int4_awq "${QX[@]}" > $L/quantize-$V.log 2>&1 \
      || { echo "  quantize FAILED"; tail -5 $L/quantize-$V.log; continue; }
    t1=$(date +%s)
    trtedge export quant/$S-$V onnx/$S-$V --externalize-weights int4_ffn --target-sm 87 "${EXTRA[@]}" > $L/export-$V.log 2>&1 \
      || { echo "  export $V FAILED"; tail -5 $L/export-$V.log; continue; }
    echo "  $V ok: quantize $((t1-t0))s export $(( $(date +%s)-t1 ))s; $(grep -h -o 'Loaded [0-9]* tensors, skipped [0-9]*' $L/export-$V.log | sort -u | tr '\n' ' ')"
  fi
  if [[ $FP16_MODELS == *" $S "* ]] && [ ! -f onnx/$S-fp16/llm/config.json ]; then
    trtedge export ckpt/$S onnx/$S-fp16 --target-sm 87 "${EXTRA[@]}" > $L/export-fp16.log 2>&1 \
      && echo "  fp16 ok; $(grep -h -o 'Loaded [0-9]* tensors, skipped [0-9]*' $L/export-fp16.log | sort -u | tr '\n' ' ')" \
      || { echo "  export fp16 FAILED"; tail -5 $L/export-fp16.log; }
  fi
  du -sh onnx/$S-* 2>/dev/null | sed 's/^/  /'
done
echo "=== ALL DONE $(date -Is)"
