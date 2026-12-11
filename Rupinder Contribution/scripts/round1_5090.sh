#!/bin/bash
# Round 1 on the RTX 5090 (the brief's Prepass 1 + Round 1), one job after another.
# Each job is still timed and written to gpu_budget.csv, and keeps the brief's 40-minute cap per job.
# Run from the repo root on the Linux desktop, training environment active, AFTER scripts/debug_5090.sh passed.
set -euo pipefail
B=gpu_budget.csv
LIM=40m        # the brief: at most 40 minutes per job

# Prepass 1: pi_old = pi_ref = base model, teacher-forced on all round-0 rollouts
timeout $LIM python train/prepass.py --rollouts rollouts/round0_scored.jsonl \
    --out rollouts/prepass1_round0.jsonl --budget-csv $B

# Round 1: three short QLoRA runs from the base model
timeout $LIM python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl \
    --out runs/dpo_r1 --budget-csv $B
timeout $LIM python train/train_pg.py --data rollouts/round0_scored.jsonl,rollouts/prepass1_round0.jsonl \
    --out runs/b2_r1 --budget-csv $B
timeout $LIM python train/train_pg.py --naive --data rollouts/round0_scored.jsonl,rollouts/prepass1_round0.jsonl \
    --out runs/naive_r1 --budget-csv $B

cat $B
echo "round 1 finished: adapters in runs/dpo_r1, runs/b2_r1, runs/naive_r1"
