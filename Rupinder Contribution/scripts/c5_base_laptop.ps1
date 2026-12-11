# C5 control, laptop side: greedy outputs of the BASE Q4_K_M model (no adapter) on the same 20 prompts.
# Compared with the base bf16 HF model on the 5090, this shows how much greedy disagreement comes from
# quantization alone, before any adapter round trip.
$exe = "sampler\build\bin\Release\a1_sampler.exe"
cmd /c start /b /wait /affinity 55401 $exe --model models\Llama-3.2-1B-Instruct-Q4_K_M.gguf --prompts rollouts\prompts_a2.jsonl `
    --out runs\c5\gguf_base.jsonl --mode a1 --G 1 --greedy --limit 20 --threads 6
