# C5, laptop side (after the round-1 adapters are copied back into runs\dpo_r1\adapter, runs\b2_r1\adapter,
# runs\naive_r1\adapter).  Run from Final_Project with .venv active, after rebuilding the sampler.
#  1. convert each PEFT adapter to GGUF with llama.cpp's convert_lora_to_gguf.py (.venv-convert, transformers 4.57.6)
#  2. greedy outputs of DPO and B2 adapters on the Q4_K_M base, first 20 prompts of prompts_a2 (plain prompt, no pruning)
#  3. perplexity of each on the first 20 stored round-0 completions (same prompts and pruning mask as sampled)
$ErrorActionPreference = "Stop"
$exe = "sampler\build\bin\Release\a1_sampler.exe"
$model = "models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
if ((Get-Item $exe).LastWriteTime -lt (Get-Item "sampler\a1_sampler.cpp").LastWriteTime) {
    throw "rebuild the sampler first:  cmake --build sampler\build --config Release -j 6"
}
New-Item -ItemType Directory -Force runs\c5 | Out-Null
foreach ($r in @("dpo_r1", "b2_r1", "naive_r1")) {
    .\.venv-convert\Scripts\python C:\Users\roop1\llama.cpp\convert_lora_to_gguf.py --base models\Llama-3.2-1B-Instruct `
        --outtype f16 --outfile "runs\$r\adapter.gguf" "runs\$r\adapter"
    if ($LASTEXITCODE -ne 0) { throw "convert failed for $r" }
}
foreach ($r in @("dpo_r1", "b2_r1")) {
    cmd /c start /b /wait /affinity 55401 $exe --model $model --lora "runs\$r\adapter.gguf" --prompts rollouts\prompts_a2.jsonl `
        --out "runs\c5\gguf_$r.jsonl" --mode a1 --G 1 --greedy --limit 20 --threads 6
    Write-Host "=== perplexity, GGUF + LoRA $r ==="
    & $exe --model $model --lora "runs\$r\adapter.gguf" --prompts rollouts\prompts_train.jsonl `
        --rescore rollouts\round0.jsonl --rescore-n 20 --rescore-mode replay --threads 6 | Select-String "perplexity"
}
Write-Host "=== perplexity, base Q4_K_M (no adapter) ==="
& $exe --model $model --prompts rollouts\prompts_train.jsonl --rescore rollouts\round0.jsonl --rescore-n 20 --rescore-mode replay --threads 6 | Select-String "perplexity"
