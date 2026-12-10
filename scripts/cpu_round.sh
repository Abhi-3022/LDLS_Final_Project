#!/usr/bin/env bash
# CPU side of one round: sample the train split, calibrate, mine DPO pairs (and C1 on round 0).
#   bash scripts/cpu_round.sh 0                                 # base model (Q4_K_M)
#   bash scripts/cpu_round.sh 1 runs/r1_b2/adapter.gguf         # round 1, from the better round-1 policy
#   bash scripts/cpu_round.sh 2 runs/r2_dpo/adapter.gguf        # bonus: round 2 rollouts -> round 3
#   bonus 3B:  HF_DIR=models/hf/Llama-3.2-3B-Instruct GGUF_Q4=models/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
#              OUT=runs/3b/round0 bash scripts/cpu_round.sh 0
set -euo pipefail
cd "$(dirname "$0")/.."
ROUND="$1"
LORA="${2:-}"
OUT="${OUT:-runs/round${ROUND}}"
PY=.venv/bin/python
ARGS=(--split train --round "$ROUND" --out "$OUT")
[[ -n "$LORA" ]] && ARGS+=(--lora "$LORA")
$PY scripts/sample.py "${ARGS[@]}"
$PY lab/tools/calibrate.py --env env/my_env.py --rollouts "$OUT/rollouts.jsonl" | tee "$OUT/calibrate.txt"
mkdir -p "$OUT/calibrate" && mv lab/out/passrate_train.csv lab/out/passrate_hist_train.csv lab/out/keep_train.jsonl "$OUT/calibrate/" 2>/dev/null || true
$PY scripts/mine_pairs.py --rollouts "$OUT/rollouts.jsonl" --tag "r${ROUND}" --out "$OUT/pairs.jsonl"
if [[ "$ROUND" == "0" ]]; then $PY checks/c1_behavior_logprobs.py --run "$OUT"; fi
