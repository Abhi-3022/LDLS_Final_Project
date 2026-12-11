#!/bin/bash
# BONUS, third round, GPU part (about 5 GPU min).  Needs from the laptop: rollouts/round2_scored.jsonl,
# rollouts/pairs_round2.jsonl.  Uses runs/dpo_r2 and runs/b2_r2 already on this machine.
# Mirrors round 2:
#   Prepass 3 for B2: pi_old = B2-r2 (start of B2's round 3), on the fresh round-2 data and the round-1 data (stale)
#   DPO-r3: continue from DPO-r2 (ref = init), on the round-2 pairs
#   B2-r3:  continue from B2-r2, fresh round-2 + stale round-1 data, each truncated-IS-weighted to the new pi_old
# Run from /data-store/rupinderk/Final_Project with .venv-bhaskera active.  40-minute cap per job, rows in gpu_budget.csv.
set -euo pipefail
B=gpu_budget.csv
LIM=40m
for f in rollouts/round2_scored.jsonl rollouts/pairs_round2.jsonl runs/dpo_r2/adapter runs/b2_r2/adapter; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
timeout $LIM python train/prepass.py --adapter runs/b2_r2/adapter --rollouts rollouts/round2_scored.jsonl \
    --out rollouts/prepass3_round2.jsonl --budget-csv $B
timeout $LIM python train/prepass.py --adapter runs/b2_r2/adapter --rollouts rollouts/round1_scored.jsonl \
    --out rollouts/prepass3_round1.jsonl --budget-csv $B
timeout $LIM python train/train_dpo.py --pairs rollouts/pairs_round2.jsonl --rollouts rollouts/round2_scored.jsonl \
    --init-adapter runs/dpo_r2/adapter --ref init --out runs/dpo_r3 --budget-csv $B
timeout $LIM python train/train_pg.py --init-adapter runs/b2_r2/adapter \
    --data rollouts/round2_scored.jsonl,rollouts/prepass3_round2.jsonl \
    --data rollouts/round1_scored.jsonl,rollouts/prepass3_round1.jsonl --out runs/b2_r3 --budget-csv $B
tail -4 $B
echo "round 3 finished: copy runs/dpo_r3, runs/b2_r3, rollouts/prepass3_*, gpu_budget.csv to the laptop"
