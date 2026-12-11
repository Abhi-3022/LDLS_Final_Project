# Analysis Q4, laptop side: held-out evaluation of the 5 LoRA-target runs (same settings as every model), then a
# table in results\q4_targets_table.csv.  About 75 minutes (15 per model).  Run from Final_Project with .venv active.
$ErrorActionPreference = "Stop"
$names = @("dpo_r1_attn_s0", "dpo_r1_attn_s1", "dpo_r1_attn_s2", "dpo_r1_s1", "dpo_r1_s2")
foreach ($r in $names) {
    if (Test-Path "eval\heldout_${r}_scored.jsonl") { Write-Host "skip $r (done)"; continue }
    powershell -ExecutionPolicy Bypass -File scripts\eval_model.ps1 -Name $r
    if (-not (Test-Path "eval\heldout_${r}_scored.jsonl")) { throw "evaluation failed for $r" }
}
python eval\pass_at_k.py --out results\q4_targets_table.csv `
    --run all_s0  eval\heldout_dpo_r1_scored.jsonl `
    --run all_s1  eval\heldout_dpo_r1_s1_scored.jsonl `
    --run all_s2  eval\heldout_dpo_r1_s2_scored.jsonl `
    --run attn_s0 eval\heldout_dpo_r1_attn_s0_scored.jsonl `
    --run attn_s1 eval\heldout_dpo_r1_attn_s1_scored.jsonl `
    --run attn_s2 eval\heldout_dpo_r1_attn_s2_scored.jsonl
