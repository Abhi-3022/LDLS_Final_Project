"""Every path and pinned constant of the project in one place (override with environment variables)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
LAB = PROJ / "lab"
LAB_ENV = LAB / "env"
LAB_TOOLS = LAB / "tools"
for _p in (LAB_ENV, LAB_TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ENV_FILE = PROJ / "env" / "my_env.py"           # our Lec27 verifier
TASKS_FILE = LAB / "data" / "tasks.jsonl"

# --- model (dense family) ------------------------------------------------------------------
MODEL_ID = os.environ.get("MODEL_ID", "meta-llama/Llama-3.2-1B-Instruct")
MODEL_REVISION = os.environ.get("MODEL_REVISION", "main")   # pinned to a commit hash in models/REVISION once downloaded
MODELS = PROJ / "models"
HF_DIR = Path(os.environ.get("HF_DIR", MODELS / "hf" / "Llama-3.2-1B-Instruct"))   # local snapshot we train AND convert
GGUF_F16 = MODELS / "Llama-3.2-1B-Instruct-F16.gguf"
GGUF_Q4 = Path(os.environ.get("GGUF_Q4", MODELS / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"))

# The Llama-3.2 chat template inserts "Today Date: <strftime_now>" by default, i.e. the prompt
# changes every day.  Pin it so mu and pi see the same tokens on every machine and every day.
CHAT_DATE = "26 Jul 2024"

# --- llama.cpp -----------------------------------------------------------------------------
LLAMA_CPP = PROJ / "third_party" / "llama.cpp"
BIN = PROJ / "build" / "bin"
# a node with a different CPU needs its own build (-march=native): point RL_SAMPLER at it
SAMPLER = Path(os.environ.get("RL_SAMPLER", BIN / "rl-sampler"))
BIN = SAMPLER.parent

# --- sampling settings that DEFINE mu (common rules of the brief) ---------------------------
TEMPERATURE = 1.0
TOP_K, TOP_P, MIN_P, REPEAT_PENALTY = 0, 1.0, 0.0, 1.0
G = 8
MAX_NEW = 384

# --- outputs ------------------------------------------------------------------------------
RUNS = PROJ / "runs"            # rollouts, logprobs, adapters, eval results per round
RESULTS = PROJ / "results"
PLOTS = PROJ / "plots"
