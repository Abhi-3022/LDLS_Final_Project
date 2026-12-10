#!/usr/bin/env bash
# Submit one GPU job ONLY after its CPU smoke test passes (rule of the brief):
#   the same script and config, 2 batches (--dry-run), on CPU, with the real 1B model.
#
#   bash scripts/submit_gpu.sh configs/r1_prepass.yaml
#   bash scripts/submit_gpu.sh configs/r1_b2.yaml
#   R1_BEST=r1_b2 bash scripts/submit_gpu.sh configs/r2_prepass.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"
PURPOSE="${2:-$(basename "$CONFIG" .yaml)}"
mkdir -p logs
SMOKE_LOG="logs/smoke_$(basename "$CONFIG" .yaml).log"
echo "[submit] CPU smoke test: .venv/bin/python -m rl.train --config $CONFIG --dry-run --device cpu"
if ! HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 .venv/bin/python -m rl.train --config "$CONFIG" --dry-run --device cpu > "$SMOKE_LOG" 2>&1; then
    echo "[submit] smoke test FAILED -- not submitting. See $SMOKE_LOG"; tail -20 "$SMOKE_LOG"; exit 1
fi
echo "[submit] smoke test passed ($SMOKE_LOG)"
sbatch --export=ALL scripts/gpu_job.sbatch "$CONFIG" "$PURPOSE"
