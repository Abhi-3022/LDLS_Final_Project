"""Off-policy RL with CPU sampling (llama.cpp) and GPU fine-tuning (Bhaskera) -- Final Project."""

import os

# transformers >= 5 swaps layers for kernels downloaded from the Hub (kernels-community/*) whenever the
# `kernels` package is installed, and re-kernelizes on every model.train()/eval() switch.  We turn that
# off: (1) it fetches untrusted remote code at run time (and fails offline on GPU nodes); (2) eval-mode
# and train-mode kernels differ numerically, so the prepass (eval) and the trainer (train) would no
# longer compute the same pi_old, and rho would not be exactly 1 at the first step.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
