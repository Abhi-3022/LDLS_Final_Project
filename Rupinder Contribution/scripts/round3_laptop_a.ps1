# BONUS, third round, laptop part A (about 1 hour 10 min; charger in, sleep off).
# Same rules as round 1 (brief: "sample from the better of DPO and B2"):
#   1. pick the round-2 sampler: DPO-r2 vs B2-r2 on the 46-task TRAIN subset (A1 + pruning, G = 8, seed 11), never
#      the held-out set.  Winner = higher mean reward; written to results\round2_sampler_choice.txt
#   2. round-2 rollouts: 212 train tasks x 8 with the winner's LoRA (seed 3000), score, C1 with the adapter,
#      calibrate, mine length-matched DPO pairs  ->  rollouts\round2_scored.jsonl, rollouts\pairs_round2.jsonl
# Run from C:\Users\roop1\Final_Project with .venv active.  Then copy round2_scored.jsonl and pairs_round2.jsonl to
# the 5090 and run scripts/round3_5090.sh there.
$ErrorActionPreference = "Stop"
$exe   = (Resolve-Path "sampler\build\bin\Release\a1_sampler.exe").Path
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
New-Item -ItemType Directory -Force logs | Out-Null

function RunSampler([string[]]$a, [string]$log) {
    $p = Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -PassThru `
            -RedirectStandardError "logs\$log.log" -RedirectStandardOutput "logs\$log.out"
    $null = $p.Handle
    $p.ProcessorAffinity = [IntPtr]0x55401
    Write-Host "  running (progress: Get-Content logs\$log.log -Tail 2)"
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "sampler failed (exit $($p.ExitCode)); see logs\$log.log" }
}

# 1. choose the round-2 sampler ---------------------------------------------------------------------------------------
foreach ($r in @("dpo_r2", "b2_r2")) {
    if (Test-Path "rollouts\pick_${r}_scored.jsonl") { Write-Host "skip pick $r (done)"; continue }
    if (-not (Test-Path "runs\$r\adapter.gguf")) { throw "runs\$r\adapter.gguf missing" }
    Write-Host "=== pick: $r ==="
    RunSampler @("--model", $model, "--lora", "runs\$r\adapter.gguf", "--prompts", "rollouts\prompts_a2.jsonl",
                 "--out", "rollouts\pick_$r.jsonl", "--stats", "results\pick_$r.json", "--mode", "a1prune",
                 "--threads", "6", "--seed", "11") "pick_$r"
    python sampler\score_rollouts.py --in "rollouts\pick_$r.jsonl" --out "rollouts\pick_${r}_scored.jsonl"
}
python sampler\compare_a2.py --out results\pick_round2.csv `
    --run base   results\a2_a1prune.json rollouts\a2_a1prune_scored.jsonl `
    --run dpo_r2 results\pick_dpo_r2.json rollouts\pick_dpo_r2_scored.jsonl `
    --run b2_r2  results\pick_b2_r2.json  rollouts\pick_b2_r2_scored.jsonl
$rows = Import-Csv results\pick_round2.csv
$d = [double]($rows | Where-Object run -eq "dpo_r2").mean_reward
$b = [double]($rows | Where-Object run -eq "b2_r2").mean_reward
$win = if ($d -ge $b) { "dpo_r2" } else { "b2_r2" }
Set-Content results\round2_sampler_choice.txt $win
Write-Host "round-2 sampler: $win  (train-subset reward dpo_r2 $d, b2_r2 $b)"

# 2. round-2 rollouts with the winner -------------------------------------------------------------------------------
$lora = "runs\$win\adapter.gguf"
Write-Host "=== round-2 rollouts, mu = Q4_K_M + $win ==="
RunSampler @("--model", $model, "--lora", $lora, "--prompts", "rollouts\prompts_train.jsonl",
             "--out", "rollouts\round2.jsonl", "--stats", "results\round2_sampler.json",
             "--mode", "a1prune", "--threads", "6", "--round", "2", "--seed", "3000") "round2_sampler"
Get-Content logs\round2_sampler.log | Select-String "stats:"
python sampler\score_rollouts.py --in rollouts\round2.jsonl --out rollouts\round2_scored.jsonl

$ErrorActionPreference = "Continue"
& $exe --model $model --lora $lora --prompts rollouts\prompts_train.jsonl --rescore rollouts\round2.jsonl `
    --rescore-n 20 --rescore-mode replay --threads 6 2> logs\round2_c1.log | Select-String "replayed|perplexity|C1"
python lab\tools\calibrate.py --env lab\env\my_env.py --rollouts rollouts\round2_scored.jsonl
python lab\tools\mine_pairs.py --env lab\env\my_env.py --rollouts rollouts\round2_scored.jsonl --out rollouts\pairs_round2.jsonl
Write-Host "`nnext: copy rollouts\round2_scored.jsonl and rollouts\pairs_round2.jsonl to the 5090, run scripts/round3_5090.sh"
