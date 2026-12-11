"""Prepass (GPU): teacher-forced log-probabilities of stored rollouts under pi_old and pi_ref.

  round 1:  python train/prepass.py --rollouts rollouts/round0_scored.jsonl --out rollouts/prepass1_round0.jsonl
            (no adapter: pi_old = pi_ref = base)
  round 2:  python train/prepass.py --adapter runs/b2_r1/adapter --rollouts rollouts/round1_scored.jsonl ...
            (pi_old = round-1 policy with its adapter, pi_ref = base with the adapter disabled)

The model is loaded exactly as the trainer loads it (--quant), so rho = pi_theta / pi_old is 1 at the first step.
Writes one row per task: old_logprobs / ref_logprobs [G][len], plus a summary of log(pi_old / mu) for analysis Q1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_prompts, make_batch, rollout_groups  # noqa: E402
from model_utils import Budget, build_policy, pick_device, token_logprobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--prompts", default="rollouts/prompts_train.jsonl")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None, help="pi_old adapter (round 2); none in round 1")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "bf16", "none"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--stack", default="bhaskera", choices=["bhaskera", "plain"],
                    help="who builds the model: the Bhaskera Stack (default) or plain transformers + PEFT")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--C", type=float, default=2.0, help="truncation level, only for the summary")
    ap.add_argument("--dry-run", action="store_true", help="CPU, tiny random model, 2 batches")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (sanity checks)")
    ap.add_argument("--cpu", action="store_true", help="force CPU (real model, use with --quant none --limit 2)")
    ap.add_argument("--budget-csv", default=None)
    args = ap.parse_args()

    budget = Budget(None if args.dry_run else args.budget_csv, f"prepass {Path(args.rollouts).name}")
    try:
        device = pick_device(args.dry_run or args.cpu)
        torch.manual_seed(0)
        # dry run: the first 2 tasks with signal, so the trainer dry runs downstream have something to train on
        groups = rollout_groups(args.rollouts, load_prompts(args.prompts), drop_zero_var=args.dry_run,
                                limit=2 if args.dry_run else args.limit)
        model = build_policy(args.model, args.quant, args.attn, device, args.dry_run, lora=bool(args.adapter),
                             init_adapter=args.adapter, trainable=False, stack=args.stack)
        model.eval()
        mask_dtype = torch.float32 if args.dry_run or args.quant == "none" else torch.bfloat16

        seqs = sorted([s for g in groups for s in g], key=lambda s: len(s.prompt_ids) + len(s.comp_ids))
        old, ref = {}, {}
        if args.dry_run:
            args.batch = 2
        n_batches = math.ceil(len(seqs) / args.batch)
        for bi in range(n_batches):
            chunk = seqs[bi * args.batch:(bi + 1) * args.batch]
            batch = make_batch(chunk, device, mask_dtype)
            with torch.no_grad():
                lp_old = token_logprobs(model, batch).cpu()
                if args.adapter:
                    with model.disable_adapter():
                        lp_ref = token_logprobs(model, batch).cpu()
                else:
                    lp_ref = lp_old
            K = batch["K"]
            for i, s in enumerate(chunk):
                n = len(s.comp_ids)
                old[(s.task_id, s.j)] = lp_old[i, K - n:].tolist()
                ref[(s.task_id, s.j)] = lp_ref[i, K - n:].tolist()
            if (bi + 1) % 20 == 0 or bi + 1 == n_batches:
                print(f"  batch {bi + 1}/{n_batches}  {budget.minutes():.1f} min", flush=True)

        # log(pi_old / mu) per token: the quantization gap (round 1) or quantization + staleness (round 2)
        diffs = []
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for g in groups:
                tid = g[0].task_id
                row = {"task_id": tid, "adapter": args.adapter, "quant": args.quant,
                       "old_logprobs": [old[(tid, s.j)] for s in g], "ref_logprobs": [ref[(tid, s.j)] for s in g]}
                f.write(json.dumps(row) + "\n")
                for s in g:
                    diffs.extend(a - b for a, b in zip(old[(tid, s.j)], s.mu))
        d = torch.tensor(diffs)
        logC = math.log(args.C)
        q = torch.quantile(d, torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])).tolist()
        summary = {
            "tokens": len(diffs), "mean": d.mean().item(), "std": d.std().item(), "mean_abs": d.abs().mean().item(),
            "quantiles_1_5_25_50_75_95_99": q,
            "frac_truncated_at_C": (d > logC).float().mean().item(),
            "frac_ratio_below_1_over_C": (d < -logC).float().mean().item(), "C": args.C,
            "minutes": budget.minutes(),
        }
        edges = torch.linspace(-3, 3, 121)
        hist = torch.histc(d.clamp(-3, 3), bins=120, min=-3, max=3).tolist()
        summary["hist_edges"] = edges.tolist()
        summary["hist_counts"] = hist
        Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if not k.startswith("hist")}, indent=1))
        print(f"wrote {len(groups)} rows -> {args.out}")
        budget.log("ok")
    except BaseException:
        budget.log("failed")
        raise


if __name__ == "__main__":
    main()
