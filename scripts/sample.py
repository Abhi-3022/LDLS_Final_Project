"""CPU sampling of one round (Part A sampler) -> rollout file + statistics.

    python scripts/sample.py --split train   --round 0 --out runs/round0                  # A1 (shared prefix)
    python scripts/sample.py --split train   --round 0 --out runs/a2_pruned --prune       # A1 + A2 (pruned schema)
    python scripts/sample.py --split train   --round 0 --out runs/naive --mode naive      # baseline
    python scripts/sample.py --split heldout --G 16 --out runs/eval_base                  # evaluation
    python scripts/sample.py ... --lora runs/r1_b2/adapter.gguf                             # a trained policy

Writes <out>/rollouts.jsonl, <out>/sample.stats.json (timings, prefill/decode tokens, peak RSS,
full sampler configuration) and <out>/summary.json (mean reward, k histogram, zero-variance fraction).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths, prompts, rollouts  # noqa: E402
import sqlkit  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    G = max(len(r["rewards"]) for r in rows)
    ks = [int(sum(1 for x in r["rewards"] if x > 0)) for r in rows]
    hist = Counter(ks)
    n = len(rows)
    lens = [len(t) for r in rows for t in r["token_ids"]]
    fin = Counter(f for r in rows for f in r["finish_reason"])
    errs = Counter((e or "ok").split(":")[0] for r in rows for e in r.get("verifier_errors", []))
    return {"tasks": n, "G": G, "mean_reward": sum(sum(r["rewards"]) for r in rows) / sum(len(r["rewards"]) for r in rows),
            "k_hist": {k: hist.get(k, 0) for k in range(G + 1)},
            "frac_k0": hist.get(0, 0) / n, "frac_kG": hist.get(G, 0) / n,
            "zero_variance_frac": (hist.get(0, 0) + hist.get(G, 0)) / n,
            "mean_completion_tokens": sum(lens) / len(lens), "finish": dict(fin), "verifier_outcomes": dict(errs.most_common(8))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="shared", choices=["shared", "naive", "greedy"])
    ap.add_argument("--prune", action="store_true", help="A2(b): structure-aware schema pruning")
    ap.add_argument("--model", default=str(paths.GGUF_Q4))
    ap.add_argument("--lora", default=None, help="GGUF LoRA adapter (convert_lora_to_gguf.py output)")
    ap.add_argument("-G", type=int, default=paths.G)
    ap.add_argument("--max-new", type=int, default=paths.MAX_NEW)
    ap.add_argument("--seed", type=int, default=None, help="default: 1000 + round")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--tasks-per-batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only")
    ap.add_argument("--tasks", default=None, help="tasks jsonl (default: lab/data/tasks.jsonl)")
    ap.add_argument("--tokenizer", default=None, help="HF dir of the model (bonus 3B: models/hf/Llama-3.2-3B-Instruct)")
    ap.add_argument("--extra", default="", help="extra rl-sampler flags, e.g. '--no-repack'")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else 1000 + args.round
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    all_tasks = rollouts.read_jsonl(args.tasks) if args.tasks else sqlkit.load_tasks()
    tasks = [t for t in all_tasks if args.split == "all" or t["split"] == args.split]
    if args.limit:
        tasks = tasks[: args.limit]
    tok = prompts.get_tokenizer(args.tokenizer)
    jobs = prompts.make_jobs(tasks, prune=args.prune, tok=tok)
    lora = Path(args.lora) if args.lora else None
    res = rollouts.run_sampler(jobs, out, mode=args.mode, G=args.G, max_new=args.max_new, seed=seed,
                               threads=args.threads, tasks_per_batch=args.tasks_per_batch, model=Path(args.model),
                               lora=lora, tag="sample", extra_args=args.extra.split() if args.extra else None)
    meta = rollouts.sampler_meta(res["stats"], round_=args.round, seed=seed, model=Path(args.model), lora=lora,
                                 pruned=args.prune)
    rows = rollouts.assemble(jobs, res["out"], {t["task_id"]: t for t in tasks}, meta, tok=tok)
    rollouts.write_jsonl(out / "rollouts.jsonl", rows)
    summ = summarize(rows)
    summ["sampler_stats"] = {k: res["stats"].get(k) for k in
                             ("wall_s", "rollouts_per_hour", "prefill_tokens", "prefill_tokens_per_task",
                              "prompt_tokens_per_task", "decode_tokens", "decode_tok_per_s", "kv_cells_peak",
                              "kv_mib_peak", "peak_rss_gb", "major_faults")}
    summ["pruned"] = args.prune
    if args.prune:
        summ["mean_tables_kept"] = sum(len(j["tables"]) for j in jobs) / len(jobs)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
