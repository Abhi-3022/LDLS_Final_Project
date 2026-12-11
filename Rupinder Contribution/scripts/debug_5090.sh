#!/bin/bash
# Debugging on the RTX 5090 (not graded runs): the REAL 1B model in QLoRA NF4, a full prepass and 3 steps of
# each trainer, to catch memory / bitsandbytes / data errors before they cost A100 time.  Each GPU job gets a row in
# gpu_budget.csv (label "debug ...").  Run from the repo root on the Linux desktop with the training environment active.
set -euo pipefail
# every GPU job gets a row in gpu_budget.csv (brief: one row per job, failed jobs count)
gpu() {
  local label="$1"; shift
  local t0=$(date +%s) o=ok
  "$@" || o=failed
  local t1=$(date +%s)
  echo "$(date +%F),$label,$(awk "BEGIN{printf \"%.1f\", ($t1-$t0)/60}"),$o" >> gpu_budget.csv
  [ "$o" = ok ]
}
gpu "debug prepass" python train/prepass.py --rollouts rollouts/round0_scored.jsonl --out runs/debug/prepass.jsonl --quant nf4
gpu "debug b2 3 steps" python train/train_pg.py --data rollouts/round0_scored.jsonl,runs/debug/prepass.jsonl --out runs/debug/b2 --max-steps 3
gpu "debug naive 3 steps" python train/train_pg.py --naive --data rollouts/round0_scored.jsonl,runs/debug/prepass.jsonl --out runs/debug/naive --max-steps 3
gpu "debug dpo 3 steps" python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl --out runs/debug/dpo --max-steps 3
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "debug runs finished"
