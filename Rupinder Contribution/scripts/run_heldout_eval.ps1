# Step 28: held-out evaluation on the laptop CPU (brief: held-out split, 16 samples per task, pass@1 and pass@8 with
# the unbiased estimator).  40 held-out tasks (4 templates never trained on), same sampler as training
# (A1 + pruning, T = 1.0, no truncation, max 384 tokens), G = 16, the same seed for every model.
# Models: base, DPO-r1, B2-r1, naive-r1, DPO-r2, B2-r2, plus DPO-r2 with the base as reference (round-2 ablation).
# About 15 minutes per model, ~2 hours in total: run it overnight, charger in, laptop set not to sleep.
# Needs runs\dpo_r2, runs\dpo_r2_refbase, runs\b2_r2 copied back from the 5090.  Run from Final_Project, .venv active.
# "Continue", not "Stop": Windows PowerShell turns any stderr line of a native program (the converter's INFO log)
# into an error when stderr is redirected; every step below checks its own result instead.
$ErrorActionPreference = "Continue"
$exe   = (Resolve-Path "sampler\build\bin\Release\a1_sampler.exe").Path
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
New-Item -ItemType Directory -Force eval, logs | Out-Null

python sampler\make_prompts.py --split heldout --out rollouts\prompts_heldout.jsonl

# round-2 adapters -> GGUF (round-1 ones were converted for C5)
foreach ($r in @("dpo_r2", "dpo_r2_refbase", "b2_r2")) {
    if (-not (Test-Path "runs\$r\adapter.gguf")) {
        .\.venv-convert\Scripts\python C:\Users\roop1\llama.cpp\convert_lora_to_gguf.py --base models\Llama-3.2-1B-Instruct `
            --outtype f16 --outfile "runs\$r\adapter.gguf" "runs\$r\adapter" 2>$null | Out-Null
        if (-not (Test-Path "runs\$r\adapter.gguf")) { throw "convert failed for $r" }
    }
}

$models = [ordered]@{ "base" = $null; "dpo_r1" = "runs\dpo_r1\adapter.gguf"; "b2_r1" = "runs\b2_r1\adapter.gguf";
                      "naive_r1" = "runs\naive_r1\adapter.gguf"; "dpo_r2" = "runs\dpo_r2\adapter.gguf";
                      "b2_r2" = "runs\b2_r2\adapter.gguf"; "dpo_r2_refbase" = "runs\dpo_r2_refbase\adapter.gguf" }
foreach ($name in $models.Keys) {
    if (Test-Path "eval\heldout_${name}_scored.jsonl") { Write-Host "skip $name (done)"; continue }
    $a = @("--model", $model, "--prompts", "rollouts\prompts_heldout.jsonl", "--out", "eval\heldout_$name.jsonl",
           "--stats", "eval\heldout_${name}_stats.json", "--mode", "a1prune", "--G", "16", "--threads", "6", "--seed", "4242")
    if ($models[$name]) { $a += @("--lora", $models[$name]) }
    Write-Host "=== $name ===  (progress: Get-Content logs\eval_$name.log -Tail 2)"
    $p = Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -PassThru `
            -RedirectStandardError "logs\eval_$name.log" -RedirectStandardOutput "logs\eval_$name.out"
    $null = $p.Handle
    $p.ProcessorAffinity = [IntPtr]0x55401
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "sampler failed for $name (exit $($p.ExitCode)); see logs\eval_$name.log" }
    python sampler\score_rollouts.py --in "eval\heldout_$name.jsonl" --out "eval\heldout_${name}_scored.jsonl"
}

$runs = @()
foreach ($name in $models.Keys) { $runs += @("--run", $name, "eval\heldout_${name}_scored.jsonl") }
python eval\pass_at_k.py @runs
