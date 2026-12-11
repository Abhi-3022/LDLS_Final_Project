#!/bin/bash
# Round 2 on the RTX 5090 (brief: Prepass 2 + Round 2).  Needs from the laptop: rollouts/round1_scored.jsonl,
# rollouts/pairs_round1.jsonl, rollouts/prompts_train.jsonl (unchanged), and runs/dpo_r1, runs/b2_r1 from round 1.
# Each job: 40-minute cap, row in gpu_budget.csv.  Run from the repo root with the training env active.
set -euo pipefail
B=gpu_budget.csv
LIM=40m

# Prepass 2 for B2: pi_old = the B2 round-1 policy (start of B2's round 2), pi_ref = base (adapter disabled),
# on the fresh round-1 data AND on the stale round-0 data (which is then reweighted to the new pi_old).
timeout $LIM python train/prepass.py --adapter runs/b2_r1/adapter --rollouts rollouts/round1_scored.jsonl \
    --out rollouts/prepass2_round1.jsonl --budget-csv $B
timeout $LIM python train/prepass.py --adapter runs/b2_r1/adapter --rollouts rollouts/round0_scored.jsonl \
    --out rollouts/prepass2_round0.jsonl --budget-csv $B

# Iterative DPO on the fresh pairs, continuing from DPO round 1.
#   main run:  reference = the round-1 policy (--ref init): each round only has to improve on the previous one
#   ablation:  reference = the base model (--ref base): every round stays anchored to the original model
timeout $LIM python train/train_dpo.py --pairs rollouts/pairs_round1.jsonl --rollouts rollouts/round1_scored.jsonl \
    --init-adapter runs/dpo_r1/adapter --ref init --out runs/dpo_r2 --budget-csv $B
timeout $LIM python train/train_dpo.py --pairs rollouts/pairs_round1.jsonl --rollouts rollouts/round1_scored.jsonl \
    --init-adapter runs/dpo_r1/adapter --ref base --out runs/dpo_r2_refbase --budget-csv $B

# B2 round 2: continue from B2 round 1, fresh round-1 data (mu = Q4_K_M + DPO-r1 LoRA) mixed with stale
# round-0 data (mu = Q4_K_M base), each truncated-IS-weighted to the new pi_old.
timeout $LIM python train/train_pg.py --init-adapter runs/b2_r1/adapter \
    --data rollouts/round1_scored.jsonl,rollouts/prepass2_round1.jsonl \
    --data rollouts/round0_scored.jsonl,rollouts/prepass2_round0.jsonl --out runs/b2_r2 --budget-csv $B

cat $B
echo "round 2 finished: runs/dpo_r2, runs/dpo_r2_refbase, runs/b2_r2"
