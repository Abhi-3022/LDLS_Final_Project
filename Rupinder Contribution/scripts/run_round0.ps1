# Step 19-20: round-0 rollouts on all 212 training tasks with the A1 + pruning sampler (behaviour policy mu =
# Q4_K_M base model, T = 1.0, no truncation, G = 8, max 384 new tokens), then calibrate and mine DPO pairs.
# Run from C:\Users\roop1\Final_Project with .venv active.  About 40 minutes.
$ErrorActionPreference = "Stop"
$exe   = "sampler\build\bin\Release\a1_sampler.exe"
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"

if ((Get-Item $exe).LastWriteTime -lt (Get-Item "sampler\a1_sampler.cpp").LastWriteTime) {
    throw "a1_sampler.exe is older than a1_sampler.cpp: run  cmake --build sampler\build --config Release -j 6  first"
}

python sampler\make_prompts.py --split train --out rollouts\prompts_train.jsonl

cmd /c start /b /wait /affinity 55401 $exe --model $model --prompts rollouts\prompts_train.jsonl `
    --out rollouts\round0.jsonl --stats results\round0_sampler.json --mode a1prune --threads 6 --round 0 --seed 1000
if (-not (Test-Path rollouts\round0.jsonl)) { throw "sampler failed" }

python sampler\score_rollouts.py --in rollouts\round0.jsonl --out rollouts\round0_scored.jsonl

# C1 on the round-0 file itself (20 stored completions)
& $exe --model $model --prompts rollouts\prompts_train.jsonl --rescore rollouts\round0.jsonl --rescore-n 20 --rescore-mode replay --threads 6

# Lec27 tools, unchanged: k per task, zero-gradient fraction, keep set; then length-matched DPO pairs
python lab\tools\calibrate.py --env lab\env\my_env.py --rollouts rollouts\round0_scored.jsonl
python lab\tools\mine_pairs.py --env lab\env\my_env.py --rollouts rollouts\round0_scored.jsonl --out rollouts\pairs_round0.jsonl
