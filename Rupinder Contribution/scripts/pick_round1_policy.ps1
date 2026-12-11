# Which round-1 policy samples round 1: "the better of DPO and B2" (the brief).  Measured on the 46-task TRAIN subset
# (2 per training template), same sampler (A1 + pruning, T = 1, G = 8) and seed as the Part A base run, so the
# held-out split is never used to make a training decision.  About 10 minutes per adapter.
$ErrorActionPreference = "Stop"
$exe = "sampler\build\bin\Release\a1_sampler.exe"
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
foreach ($r in @("dpo_r1", "b2_r1")) {
    cmd /c start /b /wait /affinity 55401 $exe --model $model --lora "runs\$r\adapter.gguf" --prompts rollouts\prompts_a2.jsonl `
        --out "rollouts\pick_$r.jsonl" --stats "results\pick_$r.json" --mode a1prune --threads 6 --seed 11
    if (-not (Test-Path "rollouts\pick_$r.jsonl")) { throw "sampler failed for $r" }
    python sampler\score_rollouts.py --in "rollouts\pick_$r.jsonl" --out "rollouts\pick_${r}_scored.jsonl"
}
python sampler\compare_a2.py --out results\pick_round1.csv `
    --run base   results\a2_a1prune.json rollouts\a2_a1prune_scored.jsonl `
    --run dpo_r1 results\pick_dpo_r1.json rollouts\pick_dpo_r1_scored.jsonl `
    --run b2_r1  results\pick_b2_r1.json  rollouts\pick_b2_r1_scored.jsonl
