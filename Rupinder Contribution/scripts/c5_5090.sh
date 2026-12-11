#!/bin/bash
# C5, GPU side (RTX 5090): merged HF model (bf16 base + adapter, merged) for the DPO and B2 round-1 adapters:
# greedy outputs on the same 20 prompts as the GGUF side, and perplexity on the same 20 round-0 completions.
# Needs rollouts/prompts_a2.jsonl copied over from the laptop.  Run from the repo root, training env active.
set -euo pipefail
for r in dpo_r1 b2_r1; do
  timeout 40m python train/c5_hf.py --adapter runs/$r/adapter --out runs/c5/hf_$r.jsonl --budget-csv gpu_budget.csv
done
