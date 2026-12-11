# Laptop: move the earlier (plain-stack) round-1 / round-2 / held-out results to archive_plain_stack\ before the
# Bhaskera re-run (nothing is deleted).  Kept in place because they do not depend on the fine-tuning stack:
# round 0, Part A, prompts, and the BASE model's held-out evaluation (eval\heldout_base*).
# Run from C:\Users\roop1\Final_Project.
$A = "archive_plain_stack"
if (Test-Path $A) { Write-Host "$A already exists: nothing moved"; exit }
New-Item -ItemType Directory -Force "$A\runs", "$A\rollouts", "$A\eval", "$A\results" | Out-Null
foreach ($d in @("dpo_r1", "b2_r1", "naive_r1", "dpo_r2", "dpo_r2_refbase", "b2_r2", "c5")) {
    if (Test-Path "runs\$d") { Move-Item "runs\$d" "$A\runs\$d" }
}
Get-ChildItem rollouts -File | Where-Object { $_.Name -match '^(prepass|round1|pairs_round1|pick_)' } |
    ForEach-Object { Move-Item $_.FullName "$A\rollouts\" }
Get-ChildItem eval -File | Where-Object { $_.Name -like 'heldout_*' -and $_.Name -notlike 'heldout_base*' } |
    ForEach-Object { Move-Item $_.FullName "$A\eval\" }
foreach ($f in @("pick_round1.csv", "pick_dpo_r1.json", "pick_b2_r1.json", "heldout_table.csv", "round1_sampler.json", "ess.csv")) {
    if (Test-Path "results\$f") { Move-Item "results\$f" "$A\results\$f" }
}
Copy-Item gpu_budget.csv "$A\gpu_budget_plain_stack.csv"
Write-Host "moved old results to $A\"
