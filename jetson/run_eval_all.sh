#!/bin/bash
# Host side (Jetson): the whole answer-quality check, in order. Resumable (finished steps are skipped).
#   MMLU (1,000 zero-shot): all four 4-bit formats per model, plus both FP16 runtimes at 0.8B (harness check)
#   GSM8K (200 zero-shot, step by step): Edge-LLM INT4 + INT4 head and llama.cpp Q4_0 per model
# Launch: nohup setsid ~/gc/runs/llm-bench/scripts/run_eval_all.sh > ~/gc/runs/llm-bench/out/eval-all.log 2>&1 < /dev/null &
E=$HOME/gc/runs/llm-bench/scripts/eval_model.sh
for S in qwen3.5-0.8b qwen3.5-2b qwen3.5-4b; do
  X=(); [ $S = qwen3.5-0.8b ] && X=(trt-fp16 lcpp-F16)
  $E $S mmlu trt-int4awq-h4 lcpp-Q4_0 trt-int4awq lcpp-Q4_K_M "${X[@]}"
done
for S in qwen3.5-0.8b qwen3.5-2b qwen3.5-4b; do
  $E $S gsm8k trt-int4awq-h4 lcpp-Q4_0
done
echo "ALL_EVAL_DONE $(date -Is)"
