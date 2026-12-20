#!/bin/bash
# Host side (Jetson): answer-quality check for one model, one task.
# Usage: eval_model.sh <short> <task> <config ...>   config = trt-<variant> | lcpp-<quant>
# task = mmlu | gsm8k (or a smoke subset: mmlu5, gsm8k2); question sets in ~/gc/runs/llm-bench/eval/.
# Each config is one run_one.sh step (label <short>__<config>__<task>), skipped if it already succeeded.
set -uo pipefail
S=$1; T=$2; shift 2
R=$HOME/gc/runs/llm-bench/scripts/run_one.sh
D=$HOME/gc/data/llm
case $T in mmlu*) MAXT=16;; gsm8k*) MAXT=512;; *) echo "unknown task $T"; exit 1;; esac
for C in "$@"; do
  L="${S}__${C}__${T}"
  case $C in
    trt-*) V=${C#trt-}
      [ -f "$D/engines/$S-$V/llm/config.json" ] || { echo "no engine for $S-$V"; continue; }
      $R "$L" /job/src/TensorRT-Edge-LLM/build/bin/llm_inference --engine-dir /data/engines/$S-$V/llm \
         --input-file /job/eval/edgellm_$T.json --output-file "/job/out/runs/$L/out.json" ;;
    lcpp-*) Q=${C#lcpp-}
      [ -f "$D/gguf/$S-$Q.gguf" ] || { echo "no GGUF for $S-$Q"; continue; }
      $R "$L" python3 /job/scripts/lcpp_eval.py --model /data/gguf/$S-$Q.gguf --input /job/eval/$T.jsonl \
         --max-tokens $MAXT --output "/job/out/runs/$L/out.json" ;;
    *) echo "unknown config $C" ;;
  esac
done
echo "=== $S $T done $(date -Is)"
