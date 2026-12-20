#!/bin/bash
# Host side (Jetson): benchmark one model with both runtimes, same shapes as
# NVIDIA's Edge-LLM benchmark recipe (engine max input 2048, KV 2200, batch 1):
#   pp2048      prefill of a 2048-token prompt
#   tg128-d2048 128 generated tokens after a 2048-token context
#   short       128-token prompt + 128 generated tokens
# Usage: bench_model.sh <short> [trt|lcpp|all] [variant ...]
#   variants default: trt -> int4awq (+fp16 if exported); lcpp -> Q4_K_M Q4_0 (+F16 if present)
set -uo pipefail
S=$1; WHICH=${2:-all}; shift 2 2>/dev/null; VARIANTS=("$@")
R=$HOME/gc/runs/llm-bench/scripts/run_one.sh
D=$HOME/gc/data/llm
TRT=/job/src/TensorRT-Edge-LLM/build/bin
LCPP=/job/src/llama.cpp/build/bin

trt() {   # trt <variant>
  local V=$1 E=/data/engines/$S-$1 L="${S}__trt-$1"
  [ -d "$D/onnx/$S-$V/llm" ] || { echo "no ONNX for $S-$V"; return; }
  [ -f "$D/engines/$S-$V/llm/config.json" ] || \
    $R "${L}__build" $TRT/llm_build --onnx-dir /data/onnx/$S-$V/llm --engine-dir $E/llm \
       --max-batch-size 1 --max-input-len 2048 --max-kv-cache-capacity 2200 || return
  $R "${L}__sanity" $TRT/llm_inference --engine-dir $E/llm --input-file /job/scripts/prompt.json \
     --output-file "/job/out/runs/${L}__sanity/out.json"
  $R "${L}__pp2048" $TRT/llm_bench --engine-dir $E/llm --mode fixed_round --input-len 2048 \
     --batch-size 1 --warmup 3 --iterations 10 --output-dir "/job/out/runs/${L}__pp2048/report"
  $R "${L}__tg128-d2048" $TRT/llm_bench --engine-dir $E/llm --mode generate --input-len 2048 --osl 128 \
     --batch-size 1 --warmup 3 --iterations 10 --output-dir "/job/out/runs/${L}__tg128-d2048/report"
  $R "${L}__short" $TRT/llm_bench --engine-dir $E/llm --mode generate --input-len 128 --osl 128 \
     --batch-size 1 --warmup 3 --iterations 10 --output-dir "/job/out/runs/${L}__short/report"
}

lcpp() {  # lcpp <quant>
  local Q=$1 M=/data/gguf/$S-$1.gguf L="${S}__lcpp-$1"
  [ -f "$D/gguf/$S-$Q.gguf" ] || { echo "no GGUF for $S-$Q"; return; }
  local B=("$LCPP/llama-bench" -m "$M" -ngl 99 -fa on -lm none -r 5 -o json)
  $R "${L}__pp2048"      "${B[@]}" -p 2048 -n 0
  $R "${L}__tg128-d2048" "${B[@]}" -p 0 -n 128 -d 2048
  $R "${L}__short"       "${B[@]}" -p 128 -n 128
  $R "${L}__sanity" "$LCPP/llama-cli" -m "$M" -ngl 99 -fa on -lm none -c 4096 -st --temp 0 --top-k 1 -n 128 \
     --chat-template-kwargs '{"enable_thinking":false}' --no-display-prompt \
     -p "Explain in three sentences why the sky is blue."
}

if [ "$WHICH" = trt ] || [ "$WHICH" = all ]; then
  if [ ${#VARIANTS[@]} -gt 0 ] && [ "$WHICH" = trt ]; then for V in "${VARIANTS[@]}"; do trt "$V"; done
  else trt int4awq; [ -d "$D/onnx/$S-fp16" ] && trt fp16; fi
fi
if [ "$WHICH" = lcpp ] || [ "$WHICH" = all ]; then
  if [ ${#VARIANTS[@]} -gt 0 ] && [ "$WHICH" = lcpp ]; then for Q in "${VARIANTS[@]}"; do lcpp "$Q"; done
  else lcpp Q4_K_M; lcpp Q4_0; [ -f "$D/gguf/$S-F16.gguf" ] && lcpp F16; fi
fi
echo "=== $S $WHICH done $(date -Is)"
