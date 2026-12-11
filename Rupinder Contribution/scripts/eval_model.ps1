# Held-out evaluation of ONE model, same settings as run_heldout_eval.ps1 (40 held-out tasks, A1 + pruning,
# G = 16, seed 4242, 6 P-cores).  Converts the adapter to GGUF if needed.  About 15 minutes.
#     powershell -ExecutionPolicy Bypass -File scripts\eval_model.ps1 -Name b2_r2_fresh
#     powershell -ExecutionPolicy Bypass -File scripts\eval_model.ps1 -Name base          (no adapter)
param([Parameter(Mandatory = $true)][string]$Name)
$ErrorActionPreference = "Continue"
$exe   = (Resolve-Path "sampler\build\bin\Release\a1_sampler.exe").Path
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
New-Item -ItemType Directory -Force eval, logs | Out-Null
if (-not (Test-Path rollouts\prompts_heldout.jsonl)) {
    python sampler\make_prompts.py --split heldout --out rollouts\prompts_heldout.jsonl
}
$a = @("--model", $model, "--prompts", "rollouts\prompts_heldout.jsonl", "--out", "eval\heldout_$Name.jsonl",
       "--stats", "eval\heldout_${Name}_stats.json", "--mode", "a1prune", "--G", "16", "--threads", "6", "--seed", "4242")
if ($Name -ne "base") {
    if (-not (Test-Path "runs\$Name\adapter.gguf")) {
        .\.venv-convert\Scripts\python C:\Users\roop1\llama.cpp\convert_lora_to_gguf.py --base models\Llama-3.2-1B-Instruct `
            --outtype f16 --outfile "runs\$Name\adapter.gguf" "runs\$Name\adapter" 2>$null | Out-Null
        if (-not (Test-Path "runs\$Name\adapter.gguf")) { throw "convert failed for $Name" }
    }
    $a += @("--lora", "runs\$Name\adapter.gguf")
}
$p = Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -PassThru `
        -RedirectStandardError "logs\eval_$Name.log" -RedirectStandardOutput "logs\eval_$Name.out"
$null = $p.Handle
$p.ProcessorAffinity = [IntPtr]0x55401
Write-Host "evaluating $Name (progress: Get-Content logs\eval_$Name.log -Tail 2)"
$p.WaitForExit()
if ($p.ExitCode -ne 0) { throw "sampler failed for $Name (exit $($p.ExitCode)); see logs\eval_$Name.log" }
python sampler\score_rollouts.py --in "eval\heldout_$Name.jsonl" --out "eval\heldout_${Name}_scored.jsonl"
