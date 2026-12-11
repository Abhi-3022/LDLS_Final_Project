> **Rupinder Kaur (PhD25016), individual contribution: a second, independent implementation of the project.**
> The team's submitted pipeline and results are in the repository root (A100 on the cluster, bf16 LoRA).
> This folder is a separate run of the same brief on different hardware: a Windows laptop CPU for sampling and
> an RTX 5090 for training (NF4 + LoRA through the Bhaskera Stack). Its numbers differ from the team's and are
> **not** used in the team report. Its own 4-page write-up and talk are in `report/`. Large data files
> (rollouts, adapters, held-out outputs) are not uploaded; `results/hashes.sha256` lists them.

# Final Project: Off-Policy RL with CPU Sampling and GPU Fine-Tuning

- **Model family:** dense transformer, `meta-llama/Llama-3.2-1B-Instruct`
- **Environment:** Lec27 campus text-to-SQL (`lab/`), verifier `lab/env/my_env.py`
- **Behaviour policy µ:** Q4_K_M GGUF in llama.cpp on a laptop CPU (build b12431, commit `a946eb541`, MSVC, CPU only)
- **Policy πθ:** NF4 base + LoRA (r = 16, α = 32, attention + MLP projections), built with the **Bhaskera Stack**
  (github.com/dcll-iiitd/Bhaskera) on one RTX 5090. Our DPO and clipped off-policy PG losses train it.
- **A2 option:** (b) structure-aware pruning (schema tables chosen from the question; evicted spans are masked
  identically in the trainer).

## 1. Layout

| Path | Contents |
|---|---|
| `sampler/` | `a1_sampler.cpp` (C++ sampler: A1 prefix sharing, A1 + pruning, naive baseline, replay/rescore, LoRA). Prompt rendering, pruning selector, scoring, Part A comparison, C5 compare |
| `losses/losses.py` | `dpo_loss`, `pg_loss` (truncated IS weight, PPO clip, k3 KL; `naive=True` ablation), group advantages, pruning mask |
| `tests/` | C2, C3, C4, pruning-mask tests, Bhaskera equivalence; **`run_all_checks.ps1` runs C1–C5** |
| `train/` | `prepass.py` (πold and πref log-probs), `train_dpo.py`, `train_pg.py`, `c5_hf.py`, `model_utils.py` (Bhaskera model build) |
| `eval/` | `pass_at_k.py` (unbiased pass@k) and held-out outputs |
| `analysis/` | `ess.py` (Q2), `make_plots.py` (all plots) |
| `configs/bhaskera_policy.yaml` | Bhaskera model config (NF4 QLoRA, LoRA targets, DDP) |
| `scripts/` | one script per pipeline step (`.ps1` = laptop, `.sh` = 5090) |
| `lab/` | Lec27 lab kit (tasks, 3 databases, calibrate / mine_pairs tools) and our verifier |
| `rollouts/`, `eval/*.jsonl`, `runs/` | data and adapters. Large and not committed; see `results/hashes.sha256` |
| `results/` | all tables (`part_a_table.csv`, `pick_round1.csv`, `ess.csv`, `heldout_table.csv`, `q5_seeds_table.csv`) and `plots/` |
| `gpu_budget.csv` | one row per GPU job: date, purpose, minutes, outcome |
| `archive_plain_stack/` | the first run of rounds 1–2, trained with plain PyTorch + PEFT before switching to Bhaskera (kept for comparison) |

## 2. Environments

**Laptop** (Windows 11, Intel Core Ultra 7 155H; sampler pinned to the 6 P-cores, affinity mask `0x55401`, 6 threads):

| Environment | Use | Versions |
|---|---|---|
| `.venv` (Python 3.13) | prompts, scoring, CPU checks, evaluation, plots | torch 2.11.0+cpu, transformers 5.24.1, peft 0.22.0, trl 1.19.0 (C3 reference only), numpy 2.2.6, matplotlib 3.11.2 |
| `.venv-convert` | llama.cpp converters (`convert_hf_to_gguf.py`, `convert_lora_to_gguf.py`) | transformers 4.57.6, gguf 0.19.0 |
| llama.cpp | sampler build | b12431 / `a946eb541`, CMake + MSVC, CPU only |

**GPU machine** (Linux, RTX 5090 32 GB, sm_120): `.venv-bhaskera` (Python 3.11 via uv). See `requirements-bhaskera.txt`.
Validated with torch 2.11.0+cu128, transformers 5.27.0, peft 0.22.0, bitsandbytes 0.50.2 and Bhaskera at commit `3e2af08df356fea3368d43b9ce1473dd0a1dd20f` (editable install). Every package version is in `requirements-bhaskera-lock.txt`.

```bash
uv venv --python 3.11 .venv-bhaskera && source .venv-bhaskera/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/dcll-iiitd/Bhaskera && git -C Bhaskera checkout 3e2af08df356fea3368d43b9ce1473dd0a1dd20f
uv pip install -e "Bhaskera[dev]"
uv pip install bitsandbytes
```

## 3. Rerun everything (in order)

Laptop commands run from the repo root with `.venv` active. 5090 commands run from the repo root with
`.venv-bhaskera` active. Files move between the two machines by copying (listed at each hand-off).

### Day 1: model and sampler
1. Get access to `meta-llama/Llama-3.2-1B-Instruct` and download it to `models/Llama-3.2-1B-Instruct`.
2. Build the GGUF (llama.cpp tree, `.venv-convert`):
   `convert_hf_to_gguf.py models/Llama-3.2-1B-Instruct --outtype f16 --outfile models/Llama-3.2-1B-Instruct-f16.gguf`,
   then `llama-quantize models/...-f16.gguf models/Llama-3.2-1B-Instruct-Q4_K_M.gguf Q4_K_M`.
   Check the hash against `results/hashes.sha256`.
3. Build the sampler. If llama.cpp is elsewhere, edit `LLAMA_DIR` in `sampler/CMakeLists.txt`:
   `cmake -S sampler -B sampler\build` then `cmake --build sampler\build --config Release -j 6`.
4. On another machine, set the thread masks in `scripts/settings.ps1`. The scripts use `/affinity 55401`.

### Part A: sampler measurements (laptop, about 45 min)
`powershell -File scripts\run_part_a.ps1`. This runs naive, A1 and A1 + pruning on 46 tasks (2 per training
template), G = 8, seed 11, and writes `results/a2_*.json` and `results/part_a_table.csv`.

### Round 0 (laptop, about 40 min)
`powershell -File scripts\run_round0.ps1`. This samples 212 training tasks × 8 (A1 + pruning, T = 1, max 384
tokens, seed 1000), scores them, runs C1 (replay), then calibrates and mines DPO pairs. It writes
`rollouts/round0_scored.jsonl` and `rollouts/pairs_round0.jsonl`.

### Part B checks (laptop, CPU)
`powershell -File tests\run_all_checks.ps1` runs C1–C5. Run C5 after round 1. On the 5090,
`bash scripts/bhaskera_check_5090.sh` checks that the Bhaskera-built model gives the same log-probs as plain
PyTorch. CPU smoke tests of every GPU script: `powershell -File scripts\dryrun_train.ps1`.

### Round 1 (5090, about 3 GPU min)
Copy `rollouts/round0_scored.jsonl`, `pairs_round0.jsonl` and `prompts_train.jsonl` to the 5090, then run
`bash scripts/round1_5090.sh`. This runs prepass 1, DPO-r1, B2-r1 and the naive ablation. Each job is capped
at 40 min and gets a row in `gpu_budget.csv`.

Then run `bash scripts/c5_5090.sh`, which produces the merged-HF side of C5.

Copy `runs/dpo_r1`, `runs/b2_r1`, `runs/naive_r1`, `runs/c5` and `rollouts/prepass1_round0.*` back to the
laptop.

### C5 and choice of round-1 sampler (laptop)
1. `scripts\c5_base_laptop.ps1` and `scripts\c5_laptop.ps1`: convert the adapters to GGUF, then produce greedy
   outputs and perplexities.
2. `scripts\pick_round1_policy.ps1`: DPO-r1 vs B2-r1 on the 46-task train subset (`results/pick_round1.csv`).
   The winner, DPO-r1, samples round 1.

### Round-1 rollouts (laptop, about 45 min)
`powershell -File scripts\run_round1.ps1` (seed 2000, DPO-r1 LoRA, C1 with the adapter, calibrate, pairs).

### Round 2 (5090, about 5 GPU min)
Copy `rollouts/round1_scored.jsonl` and `pairs_round1.jsonl` over, then run `bash scripts/round2_5090.sh`.
This runs prepass 2 on fresh and stale data, then DPO-r2 (`--ref init`), DPO-r2 (`--ref base`) and B2-r2
(fresh + stale).

For analysis Q2 (fresh data only):
```bash
python train/train_pg.py --init-adapter runs/b2_r1/adapter \
    --data rollouts/round1_scored.jsonl,rollouts/prepass2_round1.jsonl --out runs/b2_r2_fresh --budget-csv gpu_budget.csv
```
For analysis Q5 (2 more seeds of each DPO reference): `bash scripts/q5_seeds_5090.sh`. Copy the `runs/*_r2*`
folders back.

### Analysis Q4: LoRA targets
`bash scripts/q4_targets_5090.sh` (5090) trains DPO round 1 with attention-only vs all projections. The report compares their training
metrics (`runs/dpo_r1*/metrics.csv`). `scripts\q4_targets_eval.ps1` is the held-out evaluation, which was not run.

### Held-out evaluation (laptop, about 15 min per model)
1. `powershell -File scripts\run_heldout_eval.ps1` evaluates 40 tasks from 4 templates never trained on,
   G = 16, seed 4242, A1 + pruning, for 7 models, and writes `results/heldout_table.csv`.
2. `powershell -File scripts\eval_model.ps1 -Name b2_r2_fresh` evaluates any single model with the same
   settings. Then rebuild the 8-model table:
   ```powershell
   python eval\pass_at_k.py --run base eval\heldout_base_scored.jsonl --run dpo_r1 eval\heldout_dpo_r1_scored.jsonl `
     --run b2_r1 eval\heldout_b2_r1_scored.jsonl --run naive_r1 eval\heldout_naive_r1_scored.jsonl `
     --run dpo_r2 eval\heldout_dpo_r2_scored.jsonl --run b2_r2_mixed eval\heldout_b2_r2_scored.jsonl `
     --run b2_r2_fresh eval\heldout_b2_r2_fresh_scored.jsonl --run dpo_r2_refbase eval\heldout_dpo_r2_refbase_scored.jsonl
   ```
3. `scripts\q5_seeds_eval.ps1` evaluates the 4 seed runs and writes `results/q5_seeds_table.csv`.

### Bonus: third round
1. **Laptop:** `powershell -File scripts\round3_laptop_a.ps1` picks the round-2 sampler (DPO-r2 vs B2-r2 on the
   train subset), samples round 2 (seed 3000), and runs C1, calibration and pair mining.
2. **5090:** after copying `rollouts/round2_scored.jsonl` and `pairs_round2.jsonl` over, run
   `bash scripts/round3_5090.sh`. This runs prepass 3, DPO-r3 (from DPO-r2) and B2-r3 (from B2-r2, fresh + stale).
3. **Laptop:** after copying `runs/dpo_r3` and `runs/b2_r3` back, run
   `powershell -File scripts\round3_laptop_b.ps1`. It writes `results/round3_table.csv` and
   `results/plots/8_bonus_pass1_vs_round.png`.

### Analysis and plots (laptop, seconds)
```powershell
python analysis\ess.py            # results/ess.csv (Q2)
python analysis\make_plots.py     # results/plots/*.png
python scripts\hash_artifacts.py --check   # verify data files against results/hashes.sha256
```

## 4. Settings used

| | Value |
|---|---|
| Sampling | T = 1.0, top-k/top-p off, G = 8 (train) / 16 (held-out), max 384 new tokens, n_ctx 8192 |
| Verifier | last ```sql block, SELECT/WITH only, 2 s timeout, 1000-row cap, multiset match (column permutations ≤ 4 columns) on all 3 databases |
| B2 (clipped off-policy PG) | w_t = sg[min(πold/µ, C)], C = 2, ε = 0.2, k3 KL with β = 0.02, group-normalised advantages, 2 passes, lr 5e-5, 4 groups per step |
| DPO | β = 0.1, πref log-probs precomputed once, 2 epochs, 8 pairs per step, lr 5e-5 |
| Naive ablation | w = 1 and πold = µ (`train_pg.py --naive`) |
| LoRA | r = 16, α = 32, dropout 0, q/k/v/o/gate/up/down projections; πθ in NF4 + bf16 compute |

## 5. Deviations from the brief (declared)
1. **GPU:** all GPU jobs ran on our own RTX 5090, not the SLURM queue. The 40-minute cap per job (`timeout 40m`)
   and `gpu_budget.csv` were kept. Total: 25.7 GPU minutes, including the bonus round, the LoRA-target runs and the first run that was later archived. The minutes of two early debugging scripts are estimates.
   `scripts/slurm/job.sbatch` is the template for the cluster.
2. **Two training stacks:** rounds 1–2 were first trained with plain PyTorch + PEFT
   (`archive_plain_stack/`), then rerun with the Bhaskera Stack. `bhaskera_check_5090.sh` shows the two give
   bit-identical NF4 log-probs. All reported numbers are from the Bhaskera run, except `base`, which does not
   depend on the training stack.
3. **πold is NF4 + LoRA, not bf16.** The prepass uses the same NF4 model that is trained, so the step-0 check
   |log πθ − log πold| is the NF4 noise floor (1.3e-2 to 1.6e-2), not 0.
4. **C1 uses replay with identical batching.** llama.cpp on CPU is not batch-invariant: rescoring a completion
   in a different batch changes log-probs by 0.1–0.5. Replaying with the batching used when sampling
   reproduces them to < 1e-6.
5. **C5 is not near-identical.** The base-model control (no adapter) already disagrees on greedy outputs, so
   most of the gap is Q4_K_M vs NF4, not the adapter conversion.
6. **The pruning keyword table** was built from all training questions. The held-out set has 4 templates
   (40 tasks).

## 6. Data files and hashes
Large files are not committed (`.gitignore`). `results/hashes.sha256` lists SHA-256 for 128 files (1.9 GB): the
GGUF model, all rollouts, held-out outputs, adapters, training metrics and C5 outputs. Every rollout row records
its sampler configuration (model file, LoRA, mode, round, seed, temperature, top-k/top-p, max tokens,
threads), its evicted spans and its behaviour log-probs.
