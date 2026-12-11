#!/bin/bash
# Q5 repeat runs: round-2 DPO with the two reference choices, 2 more seeds each, on the SAME round-1 pairs.
# --seed changes the order the 81 pairs are visited in (the starting adapter is DPO-r1 for every run), so this
# measures run-to-run spread with the data held fixed.  Seed 0 = the existing runs/dpo_r2 and runs/dpo_r2_refbase.
# Run from /data-store/rupinderk/Final_Project with .venv-bhaskera active.  About 0.3 GPU min per run.
set -euo pipefail
B=gpu_budget.csv
for s in 1 2; do
  timeout 40m python train/train_dpo.py --pairs rollouts/pairs_round1.jsonl --rollouts rollouts/round1_scored.jsonl \
      --init-adapter runs/dpo_r1/adapter --ref init --seed $s --out runs/dpo_r2_s$s --budget-csv $B
  timeout 40m python train/train_dpo.py --pairs rollouts/pairs_round1.jsonl --rollouts rollouts/round1_scored.jsonl \
      --init-adapter runs/dpo_r1/adapter --ref base --seed $s --out runs/dpo_r2_refbase_s$s --budget-csv $B
done
tail -4 $B
echo "Q5 seeds finished: runs/dpo_r2_s1 runs/dpo_r2_s2 runs/dpo_r2_refbase_s1 runs/dpo_r2_refbase_s2"
