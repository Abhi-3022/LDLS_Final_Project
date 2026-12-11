#!/bin/bash
# Re-run of round 1 with the Bhaskera Stack building the model (train/* default --stack bhaskera).
# 1. moves the earlier (plain-stack) round-1/round-2 results to archive_plain_stack/ (nothing is deleted)
# 2. Prepass 1 + DPO / B2 / naive round 1  (scripts/round1_5090.sh: 40-minute cap per job, rows in gpu_budget.csv)
# 3. C5, GPU side (merged HF model, greedy + perplexity) for DPO-r1 and B2-r1
# Run from /data-store/rupinderk/Final_Project with: source /data-store/rupinderk/.venv-bhaskera/bin/activate
set -euo pipefail
A=archive_plain_stack
if [ ! -d "$A" ]; then
  mkdir -p $A/rollouts
  for d in runs/dpo_r1 runs/b2_r1 runs/naive_r1 runs/dpo_r2 runs/dpo_r2_refbase runs/b2_r2 runs/c5 runs/debug; do
    [ -e "$d" ] && mkdir -p "$A/$(dirname $d)" && mv "$d" "$A/$d"
  done
  for f in rollouts/prepass1_round0.jsonl rollouts/prepass1_round0.summary.json rollouts/prepass2_round0.jsonl \
           rollouts/prepass2_round0.summary.json rollouts/prepass2_round1.jsonl rollouts/prepass2_round1.summary.json \
           rollouts/round1_scored.jsonl rollouts/pairs_round1.jsonl; do
    [ -e "$f" ] && mv "$f" "$A/$f"
  done
  cp gpu_budget.csv $A/gpu_budget_plain_stack.csv     # gpu_budget.csv keeps every row (all jobs count)
  echo "old results moved to $A/"
fi
python -c "import bhaskera" || { echo "activate .venv-bhaskera first"; exit 1; }
echo "stack,bhaskera,$(date +%F)" > runs_stack.txt

bash scripts/round1_5090.sh
bash scripts/c5_5090.sh
echo "round 1 (Bhaskera) finished: runs/dpo_r1 runs/b2_r1 runs/naive_r1 runs/c5"
