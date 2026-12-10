#!/bin/bash
# One GPU job of the RL loop on this cluster: 1 x A100 (partition `medium`, node gpu04), <= 40 minutes.
# Submit through scripts/submit_gpu.sh, which runs the CPU smoke test (--dry-run) first.
#   sbatch scripts/gpu_job.sbatch <config.yaml> [purpose]
#SBATCH --job-name=ldls-rl
#SBATCH --partition=medium
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CONFIG="$1"
PURPOSE="${2:-$(basename "$CONFIG" .yaml)}"
START=$(date +%s)

record() {   # one row per job in gpu_budget.csv: date, purpose, minutes, outcome (failed jobs count too)
    local outcome="$1"
    local mins
    mins=$(python3 -c "print(round(($(date +%s) - $START) / 60, 1))")
    echo "$(date +%F),$PURPOSE,$mins,$outcome,${SLURM_JOB_ID:-local},$CONFIG,${R1_BEST:-}" >> gpu_budget.csv
}
trap 'record "killed (time limit or scancel)"; exit 143' TERM

echo "host $(hostname)  job ${SLURM_JOB_ID:-}  config $CONFIG  R1_BEST=${R1_BEST:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 USE_HUB_KERNELS=NO LDLS_BUDGET_LOGGED=1
.venv/bin/python -m rl.train --config "$CONFIG"
RC=$?
if [[ $RC -eq 0 ]]; then record "ok"; else record "failed rc=$RC"; fi
exit $RC
