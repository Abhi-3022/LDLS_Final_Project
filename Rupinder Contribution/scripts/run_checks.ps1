# Part B correctness checks on CPU (C2, C3, C4, plus the pruning-mask check).  C1 runs in the sampler (run_round0.ps1).
# Run from C:\Users\roop1\Final_Project with .venv active.  First time only:  pip install "trl" "datasets" "peft" pytest
$ErrorActionPreference = "Continue"
python tests\test_c2_bandit.py
python tests\test_c3_dpo.py
python tests\test_c4_onpolicy.py
python tests\test_prune_mask.py
