# BONUS, third round, laptop part B (about 35 min): held-out evaluation of DPO-r3 and B2-r3 (same settings as every
# other model: 40 held-out tasks, G = 16, seed 4242), then the pass@1-vs-round plot.
# Needs runs\dpo_r3 and runs\b2_r3 copied back from the 5090.  Run from Final_Project with .venv active.
$ErrorActionPreference = "Stop"
foreach ($r in @("dpo_r3", "b2_r3")) {
    if (Test-Path "eval\heldout_${r}_scored.jsonl") { Write-Host "skip $r (done)"; continue }
    powershell -ExecutionPolicy Bypass -File scripts\eval_model.ps1 -Name $r
    if (-not (Test-Path "eval\heldout_${r}_scored.jsonl")) { throw "evaluation failed for $r" }
}
python eval\pass_at_k.py --out results\round3_table.csv `
    --run base   eval\heldout_base_scored.jsonl `
    --run dpo_r1 eval\heldout_dpo_r1_scored.jsonl --run dpo_r2 eval\heldout_dpo_r2_scored.jsonl --run dpo_r3 eval\heldout_dpo_r3_scored.jsonl `
    --run b2_r1  eval\heldout_b2_r1_scored.jsonl  --run b2_r2  eval\heldout_b2_r2_scored.jsonl  --run b2_r3  eval\heldout_b2_r3_scored.jsonl
python analysis\make_plots.py
