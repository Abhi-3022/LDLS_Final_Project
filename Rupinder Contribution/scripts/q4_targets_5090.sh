#!/bin/bash
# Analysis Q4: how the LoRA targets affect training.  DPO round 1 (same 101 round-0 pairs, same settings) with LoRA on
# the attention projections only (q/k/v/o) vs the default attention + MLP (q/k/v/o/gate/up/down).
# 3 seeds each (seed = pair order): attention-only seeds 0,1,2; all-projections seeds 1,2 (seed 0 = runs/dpo_r1).
# Each run's summary.json records trainable parameters and peak GPU memory.  About 2.5 GPU min in total.
# Run from /data-store/rupinderk/Final_Project with .venv-bhaskera active.
set -euo pipefail
B=gpu_budget.csv
echo "=== CPU smoke test of the new --lora-targets option (no GPU) ==="
python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl \
    --lora-targets attn --out runs/bhcheck/dry_dpo_attn --dry-run
for s in 0 1 2; do
  timeout 40m python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl \
      --lora-targets attn --seed $s --out runs/dpo_r1_attn_s$s --budget-csv $B
done
for s in 1 2; do
  timeout 40m python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl \
      --lora-targets all --seed $s --out runs/dpo_r1_s$s --budget-csv $B
done
for r in dpo_r1_attn_s0 dpo_r1_attn_s1 dpo_r1_attn_s2 dpo_r1_s1 dpo_r1_s2; do echo "$r $(tr -d '\n ' < runs/$r/summary.json)"; done
tail -5 $B
echo "Q4 runs finished: copy runs/dpo_r1_attn_s0..s2, runs/dpo_r1_s1, runs/dpo_r1_s2 and gpu_budget.csv to the laptop"
