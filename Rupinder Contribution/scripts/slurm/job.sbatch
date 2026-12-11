#!/bin/bash
# One GPU job on Param Rudra: one GPU, at most 40 minutes (the brief's rules).  Submit from the repo root:
#   sbatch -J prepass1 scripts/slurm/job.sbatch python train/prepass.py ... --budget-csv gpu_budget.csv
# Every job must pass its CPU smoke test (--dry-run) first.  The python scripts append a row to gpu_budget.csv
# (date, purpose, minutes, outcome), also when they fail or hit the time limit.
#SBATCH --partition=__PARTITION__
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# __SETUP__  (replace with the cluster's environment setup, e.g. module load ... ; source .venv-train/bin/activate)

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
srun "$@"
