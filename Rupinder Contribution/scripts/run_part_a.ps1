# Part A measurements: naive vs A1 vs A1+A2 (structure-aware pruning) on the same 46 training tasks
# (first 2 tasks of each of the 23 training templates), G = 8, same seed, pinned to the 6 P-cores.
# Run from C:\Users\roop1\Final_Project with .venv active.  Takes about 45 minutes in total.
$ErrorActionPreference = "Stop"
$exe    = "sampler\build\bin\Release\a1_sampler.exe"
$model  = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
$prompt = "rollouts\prompts_a2.jsonl"

# stop early if the sampler binary is older than its source (i.e. it was not rebuilt)
if ((Get-Item $exe).LastWriteTime -lt (Get-Item "sampler\a1_sampler.cpp").LastWriteTime) {
    throw "a1_sampler.exe is older than a1_sampler.cpp: run  cmake --build sampler\build --config Release -j 6  first"
}

python sampler\make_prompts.py --split train --per-template 2 --out $prompt
python sampler\make_prompts.py --split train --out rollouts\prompts_train.jsonl

foreach ($m in @("a1prune", "a1", "naive")) {
    Write-Host "=== $m ==="
    cmd /c start /b /wait /affinity 55401 $exe --model $model --prompts $prompt `
        --out "rollouts\a2_$m.jsonl" --stats "results\a2_$m.json" --mode $m --threads 6 --seed 11
    if (-not (Test-Path "rollouts\a2_$m.jsonl")) { throw "sampler failed in mode $m (rebuild it: cmake --build sampler\build --config Release -j 6)" }
    python sampler\score_rollouts.py --in "rollouts\a2_$m.jsonl" --out "rollouts\a2_${m}_scored.jsonl"
}

# C1 for the pruned sampler (20 stored completions, same computation as sampling)
& $exe --model $model --prompts $prompt --rescore rollouts\a2_a1prune.jsonl --rescore-n 20 --rescore-mode replay --threads 6

python sampler\compare_a2.py `
    --run naive   results\a2_naive.json   rollouts\a2_naive_scored.jsonl `
    --run a1      results\a2_a1.json      rollouts\a2_a1_scored.jsonl `
    --run a1prune results\a2_a1prune.json rollouts\a2_a1prune_scored.jsonl
