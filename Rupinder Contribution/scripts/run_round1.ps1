# Round-1 rollouts (brief: "sample round-1 rollouts from the better of DPO and B2").  DPO round 1 won the train-subset
# comparison (results\pick_round1.csv), so the behaviour policy mu for round 1 = Q4_K_M base + DPO-r1 LoRA (GGUF).
# Same sampler as round 0: A1 + pruning, T = 1.0, no truncation, G = 8, max 384 tokens.  Then score, C1, calibrate,
# mine fresh pairs.  Run from Final_Project with .venv active.  About 40 minutes.
#
# The sampler runs as a separate process pinned to the 6 P-cores, with its messages written to logs\round1_sampler.log
# (not to this window), so clicking in the window cannot pause it.  Watch progress in another window with:
#     Get-Content logs\round1_sampler.log -Tail 3
$ErrorActionPreference = "Stop"
$exe   = (Resolve-Path "sampler\build\bin\Release\a1_sampler.exe").Path
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
$lora  = "runs\dpo_r1\adapter.gguf"
New-Item -ItemType Directory -Force logs | Out-Null

$args1 = @("--model", $model, "--lora", $lora, "--prompts", "rollouts\prompts_train.jsonl",
           "--out", "rollouts\round1.jsonl", "--stats", "results\round1_sampler.json",
           "--mode", "a1prune", "--threads", "6", "--round", "1", "--seed", "2000")
$p = Start-Process -FilePath $exe -ArgumentList $args1 -NoNewWindow -PassThru `
        -RedirectStandardError "logs\round1_sampler.log" -RedirectStandardOutput "logs\round1_sampler.out"
$null = $p.Handle                               # PowerShell quirk: without this, ExitCode is empty after exit
$p.ProcessorAffinity = [IntPtr]0x55401          # one thread per P-core (Project 1 hardware record)
Write-Host "sampling round 1 (pid $($p.Id)); progress: Get-Content logs\round1_sampler.log -Tail 3"
$p.WaitForExit()
if ($p.ExitCode -ne 0) { throw "sampler failed (exit $($p.ExitCode)); see logs\round1_sampler.log" }
Get-Content logs\round1_sampler.log | Select-String "stats:"

python sampler\score_rollouts.py --in rollouts\round1.jsonl --out rollouts\round1_scored.jsonl

$ErrorActionPreference = "Continue"     # Windows PowerShell treats redirected native stderr as errors otherwise
# C1 on the round-1 file: replay with the same model AND adapter must reproduce the stored behaviour log-probs
& $exe --model $model --lora $lora --prompts rollouts\prompts_train.jsonl --rescore rollouts\round1.jsonl `
    --rescore-n 20 --rescore-mode replay --threads 6 2> logs\round1_c1.log | Select-String "replayed|perplexity|C1"

python lab\tools\calibrate.py --env lab\env\my_env.py --rollouts rollouts\round1_scored.jsonl
python lab\tools\mine_pairs.py --env lab\env\my_env.py --rollouts rollouts\round1_scored.jsonl --out rollouts\pairs_round1.jsonl
