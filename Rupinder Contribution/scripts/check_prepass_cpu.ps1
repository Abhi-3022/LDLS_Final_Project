# Real-model correctness check of the trainer's data path, on the laptop CPU (no GPU needed, a few minutes):
# the fp32 HF model, teacher-forced on 2 round-0 tasks with the same prompt ids and pruning mask the sampler used,
# should give log-probs close to the stored behavior_logprobs (mu).  The only difference left is Q4_K_M vs fp32,
# so mean_abs of log(pi / mu) should be small (roughly 0.05-0.3).  A value near 10 would mean misaligned tokens.
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "run this from C:\Users\roop1\Final_Project (no .venv found here)" }
& $py train\prepass.py --rollouts rollouts\round0_scored.jsonl --out runs\check\prepass_cpu.jsonl --quant none --cpu --limit 2 --batch 2
if ($LASTEXITCODE -ne 0) { throw "prepass check failed" }
