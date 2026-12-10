#!/usr/bin/env bash
# Day 1: download the HF checkpoint we train, convert THE SAME files to GGUF ourselves, quantize to
# Q4_K_M, record hashes and the revision.  Needs a Hugging Face token with Llama 3.2 access:
#   hf auth login        (or: export HF_TOKEN=...)
# Bonus (3B + QLoRA):  MODEL_ID=meta-llama/Llama-3.2-3B-Instruct bash scripts/get_model.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PROJ=$PWD
PY=$PROJ/.venv/bin/python
MODEL_ID=${MODEL_ID:-meta-llama/Llama-3.2-1B-Instruct}
NAME=${MODEL_ID##*/}
HF_DIR=$PROJ/models/hf/$NAME
SUF=""; [[ "$NAME" != "Llama-3.2-1B-Instruct" ]] && SUF="_$NAME"     # the 1B files keep their original names
mkdir -p models/hf

# 1) download (login node has internet; GPU nodes read the same /Home path)
$PROJ/.venv/bin/hf download "$MODEL_ID" --local-dir "$HF_DIR" \
    --exclude "original/*"
REV=$($PY - <<EOF
from huggingface_hub import HfApi
print(HfApi().model_info("$MODEL_ID").sha)
EOF
)
echo "$MODEL_ID $REV" > "models/REVISION$SUF"
echo "revision: $REV"

# 2) convert the same checkpoint to GGUF (F16), then quantize locally to Q4_K_M (no third-party GGUF)
$PY third_party/llama.cpp/convert_hf_to_gguf.py "$HF_DIR" --outtype f16 --outfile "models/$NAME-F16.gguf"
build/bin/llama-quantize "models/$NAME-F16.gguf" "models/$NAME-Q4_K_M.gguf" Q4_K_M

# 3) hashes
(cd models && sha256sum "$NAME-F16.gguf" "$NAME-Q4_K_M.gguf" hf/"$NAME"/*.safetensors) > "models/SHA256SUMS$SUF"
cat "models/SHA256SUMS$SUF"

# 4) day-1 checks: HF loads in PyTorch, GGUF runs in llama.cpp, chat template + tokenisation identical
HF_DIR="$HF_DIR" GGUF_Q4="$PROJ/models/$NAME-Q4_K_M.gguf" DAY1_TAG="$SUF" $PY scripts/day1_check.py
