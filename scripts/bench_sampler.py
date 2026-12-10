"""Part A measurements: naive vs A1 vs A1 + A2 on the same tasks, and the dense family question.

    python scripts/bench_sampler.py                  # all parts
    python scripts/bench_sampler.py --only modes     # rollouts/hour, prefill tokens/task, decode tok/s, peak RSS
    python scripts/bench_sampler.py --only family    # llama-batched-bench: G sequences together vs G separate runs

modes  : the first --tasks train tasks, G = 8, 384 new tokens, T = 1, 32 pinned threads, the same seed
         naive   G independent runs per task: full prompt prefilled every time, one sequence decoded at a time
         A1      shared prefix resident in seq 0, llama_memory_seq_cp to G sequences, B tasks x G decoded together
         A1+A2   A1 with structure-aware schema pruning (fewer prompt tokens, smaller KV)
family : llama-batched-bench, prompt = 590 tokens (our prompt length), 128 generated tokens, npl = 1..64 parallel
         sequences, with the prompt shared (-pps, what A1 does) and not shared.  Decode is memory-bound: one
         decode step reads all ~0.8 GB of Q4_K_M weights whatever the batch size, so G sequences decoded
         together approach G x the single-sequence rate until compute (or attention over the KV) dominates.
Writes results/partA/*.json and results/partA/summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths, prompts, rollouts  # noqa: E402
import sqlkit  # noqa: E402

OUT = ROOT / "results" / "partA"
BW_GBPS = 135.7      # Project 1: read bandwidth, socket 0, 32 threads (results/summary.md)
BYTES_PER_TOKEN_GB = 0.80   # Project 1: Q4_K_M Llama-3.2-1B bytes read per decoded token


def run_modes(n_tasks: int, threads: int, seed: int) -> list[dict]:
    tasks = [t for t in sqlkit.load_tasks() if t["split"] == "train"][:n_tasks]
    tmap = {t["task_id"]: t for t in tasks}
    tok = prompts.get_tokenizer()
    rows = []
    for name, mode, prune, tpb in [("naive", "naive", False, 1), ("A1", "shared", False, 4), ("A1+A2", "shared", True, 4)]:
        jobs = prompts.make_jobs(tasks, prune=prune, tok=tok)
        r = rollouts.run_sampler(jobs, OUT / name, mode=mode, G=paths.G, seed=seed, threads=threads,
                                 tasks_per_batch=tpb, tag="bench")
        meta = rollouts.sampler_meta(r["stats"], round_=0, seed=seed, model=paths.GGUF_Q4, lora=None, pruned=prune)
        ro = rollouts.assemble(jobs, r["out"], tmap, meta, tok=tok)
        s = r["stats"]
        rows.append({"config": name, "tasks": len(tasks), "completions": s["completions"], "wall_s": s["wall_s"],
                     "rollouts_per_hour": s["rollouts_per_hour"], "prefill_tokens_per_task": s["prefill_tokens_per_task"],
                     "prompt_tokens_per_task": s["prompt_tokens_per_task"], "decode_tok_per_s": s["decode_tok_per_s"],
                     "prefill_s": s["prefill_s"], "decode_s": s["decode_s"], "sample_s": s["sample_s"],
                     "kv_mib_peak": s["kv_mib_peak"], "peak_rss_gb": s.get("peak_rss_gb"),
                     "major_faults": s.get("major_faults"),
                     "mean_reward": sum(sum(x["rewards"]) for x in ro) / sum(len(x["rewards"]) for x in ro),
                     "mean_tables": sum(len(j["tables"]) for j in jobs) / len(jobs)})
        print(json.dumps(rows[-1]))
    return rows


def run_family(threads: int) -> dict:
    npl = "1,2,4,8,16,32,64"
    res = {}
    for shared in (True, False):
        cmd = [str(paths.BIN / "llama-batched-bench"), "-m", str(paths.GGUF_Q4), "-c", "50000", "-b", "2048",
               "-ub", "512", "-npp", "590", "-ntg", "128", "-npl", npl, "-t", str(threads), "-tb", str(threads),
               "--output-format", "jsonl", "-fa", "on"] + (["-pps"] if shared else [])
        p = subprocess.run(rollouts.pin_prefix(threads) + cmd, capture_output=True, text=True)
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        res["shared_prompt" if shared else "separate_prompts"] = rows
    one = next(r for r in res["shared_prompt"] if r["pl"] == 1)
    res["roofline"] = {"bandwidth_GBps": BW_GBPS, "bytes_per_token_GB": BYTES_PER_TOKEN_GB,
                       "single_sequence_ceiling_tok_s": BW_GBPS / BYTES_PER_TOKEN_GB,
                       "measured_single_sequence_tok_s": one.get("speed_tg"),
                       "note": "decode at batch G reads the weights once per step: ceiling ~ G x the single-sequence rate "
                               "until the step becomes compute- or KV-bound"}
    res["gain_vs_separate"] = [{"G": r["pl"], "tg_tok_s": r["speed_tg"],
                                "speedup_vs_G_separate_runs": r["speed_tg"] / one["speed_tg"]} for r in res["shared_prompt"]]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["modes", "family"], default=None)
    ap.add_argument("--tasks", type=int, default=16)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=99)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "modes"):
        rows = run_modes(a.tasks, a.threads, a.seed)
        (OUT / "modes.json").write_text(json.dumps(rows, indent=2))
        with (OUT / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if a.only in (None, "family"):
        fam = run_family(a.threads)
        (OUT / "family.json").write_text(json.dumps(fam, indent=2))
        for g in fam["gain_vs_separate"]:
            print(f"G={g['G']:>3}  decode {g['tg_tok_s']:8.1f} tok/s   x{g['speedup_vs_G_separate_runs']:.2f} vs G separate runs")


if __name__ == "__main__":
    main()
