# CPU smoke tests of the GPU scripts (the brief: no GPU job before its smoke test passes).
# Tiny random model, 2 batches / 2 steps each, on the real round-0 files.  Run from Final_Project.
# Uses the project's .venv python directly (not whatever "python" is first on PATH), and stops at the first failure.
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "run this from C:\Users\roop1\Final_Project (no .venv found here)" }
function Run([string[]]$a) {
    Write-Host "`n>>> $($a -join ' ')"
    & $py @a
    if ($LASTEXITCODE -ne 0) { throw "failed: $($a -join ' ')" }
}
Run @("train\prepass.py", "--rollouts", "rollouts\round0_scored.jsonl", "--out", "runs\dry\prepass.jsonl", "--dry-run")
Run @("train\train_pg.py", "--data", "rollouts\round0_scored.jsonl,runs\dry\prepass.jsonl", "--out", "runs\dry\b2", "--dry-run")
Run @("train\train_pg.py", "--naive", "--data", "rollouts\round0_scored.jsonl,runs\dry\prepass.jsonl", "--out", "runs\dry\naive", "--dry-run")
Run @("train\train_dpo.py", "--pairs", "rollouts\pairs_round0.jsonl", "--rollouts", "rollouts\round0_scored.jsonl", "--out", "runs\dry\dpo", "--dry-run")
Write-Host "`nall dry runs PASSED"
