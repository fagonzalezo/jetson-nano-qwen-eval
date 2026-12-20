#!/bin/bash
# Host side (Jetson): speed and quality tests of the imatrix-guided GGUFs (Q4_0_imat, Q4_K_M_imat), model by model.
# Waits for homesrvr/imatrix.sh to deliver each model (~/gc/data/llm/gguf/<short>-imat.ready), then runs the same
# benchmark shapes and question sets as the runs without an imatrix. Resumable (finished steps are skipped).
# Launch: nohup setsid ~/gc/runs/llm-bench/scripts/run_imat_all.sh > ~/gc/runs/llm-bench/out/imat-all.log 2>&1 < /dev/null &
P=$HOME/gc/runs/llm-bench/scripts
for S in qwen3.5-0.8b qwen3.5-2b qwen3.5-4b; do
  until [ -f "$HOME/gc/data/llm/gguf/$S-imat.ready" ]; do sleep 60; done
  echo "=== $S $(date -Is)"
  $P/bench_model.sh $S lcpp Q4_0_imat Q4_K_M_imat
  $P/eval_model.sh $S mmlu lcpp-Q4_0_imat lcpp-Q4_K_M_imat
  $P/eval_model.sh $S gsm8k lcpp-Q4_0_imat lcpp-Q4_K_M_imat
done
echo "ALL_IMAT_DONE $(date -Is)"
