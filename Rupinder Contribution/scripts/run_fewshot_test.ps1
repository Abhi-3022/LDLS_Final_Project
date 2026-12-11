# Few-shot test: same 46 training tasks (2 per template), A1 + pruning, G = 8, same seed as the Part A run.
# Compares zero-gradient fraction and reward WITH the few-shot block against the earlier run WITHOUT it
# (rollouts\a2_a1prune_scored.jsonl).  Run from C:\Users\roop1\Final_Project with .venv active.  About 10 minutes.
$ErrorActionPreference = "Stop"
$exe   = "sampler\build\bin\Release\a1_sampler.exe"
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"

python sampler\make_prompts.py --split train --per-template 2 --fewshot --out rollouts\prompts_a2_fs.jsonl
cmd /c start /b /wait /affinity 55401 $exe --model $model --prompts rollouts\prompts_a2_fs.jsonl `
    --out rollouts\a2_fs.jsonl --stats results\a2_fs.json --mode a1prune --threads 6 --seed 11
if (-not (Test-Path rollouts\a2_fs.jsonl)) { throw "sampler failed" }
python sampler\score_rollouts.py --in rollouts\a2_fs.jsonl --out rollouts\a2_fs_scored.jsonl
& $exe --model $model --prompts rollouts\prompts_a2_fs.jsonl --rescore rollouts\a2_fs.jsonl --rescore-n 20 --rescore-mode replay --threads 6

python sampler\compare_a2.py --out results\fewshot_test.csv `
    --run plain_prune   results\a2_a1prune.json rollouts\a2_a1prune_scored.jsonl `
    --run fewshot_prune results\a2_fs.json      rollouts\a2_fs_scored.jsonl
