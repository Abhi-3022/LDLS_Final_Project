# Q5 repeat runs, laptop side: held-out evaluation of the 4 extra round-2 DPO adapters (seeds 1 and 2), same
# settings as run_heldout_eval.ps1 (40 held-out tasks, A1 + pruning, G = 16, seed 4242).  About 1 hour.
# Needs runs\dpo_r2_s1, dpo_r2_s2, dpo_r2_refbase_s1, dpo_r2_refbase_s2 copied back from the 5090.
# Writes results\q5_seeds_table.csv (does NOT touch results\heldout_table.csv).
$ErrorActionPreference = "Continue"
$exe   = (Resolve-Path "sampler\build\bin\Release\a1_sampler.exe").Path
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
$names = @("dpo_r2_s1", "dpo_r2_s2", "dpo_r2_refbase_s1", "dpo_r2_refbase_s2")
foreach ($r in $names) {
    if (-not (Test-Path "runs\$r\adapter.gguf")) {
        .\.venv-convert\Scripts\python C:\Users\roop1\llama.cpp\convert_lora_to_gguf.py --base models\Llama-3.2-1B-Instruct `
            --outtype f16 --outfile "runs\$r\adapter.gguf" "runs\$r\adapter" 2>$null | Out-Null
        if (-not (Test-Path "runs\$r\adapter.gguf")) { throw "convert failed for $r" }
    }
}
foreach ($name in $names) {
    if (Test-Path "eval\heldout_${name}_scored.jsonl") { Write-Host "skip $name (done)"; continue }
    $a = @("--model", $model, "--prompts", "rollouts\prompts_heldout.jsonl", "--out", "eval\heldout_$name.jsonl",
           "--stats", "eval\heldout_${name}_stats.json", "--mode", "a1prune", "--G", "16", "--threads", "6",
           "--seed", "4242", "--lora", "runs\$name\adapter.gguf")
    Write-Host "=== $name ===  (progress: Get-Content logs\eval_$name.log -Tail 2)"
    $p = Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -PassThru `
            -RedirectStandardError "logs\eval_$name.log" -RedirectStandardOutput "logs\eval_$name.out"
    $null = $p.Handle
    $p.ProcessorAffinity = [IntPtr]0x55401
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "sampler failed for $name (exit $($p.ExitCode)); see logs\eval_$name.log" }
    python sampler\score_rollouts.py --in "eval\heldout_$name.jsonl" --out "eval\heldout_${name}_scored.jsonl"
}
python eval\pass_at_k.py --out results\q5_seeds_table.csv `
    --run dpo_r1          eval\heldout_dpo_r1_scored.jsonl `
    --run dpo_r2_s0       eval\heldout_dpo_r2_scored.jsonl `
    --run dpo_r2_s1       eval\heldout_dpo_r2_s1_scored.jsonl `
    --run dpo_r2_s2       eval\heldout_dpo_r2_s2_scored.jsonl `
    --run refbase_s0      eval\heldout_dpo_r2_refbase_scored.jsonl `
    --run refbase_s1      eval\heldout_dpo_r2_refbase_s1_scored.jsonl `
    --run refbase_s2      eval\heldout_dpo_r2_refbase_s2_scored.jsonl
