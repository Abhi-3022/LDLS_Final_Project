"""B2: off-policy clipped policy gradient with LoRA / QLoRA (and the naive ablation with --naive).

  round 1, B2:     python train/train_pg.py --data rollouts/round0_scored.jsonl,rollouts/prepass1_round0.jsonl --out runs/b2_r1
  round 1, naive:  python train/train_pg.py --naive --data ... --out runs/naive_r1
  round 2, B2:     python train/train_pg.py --init-adapter runs/b2_r1/adapter \\
                       --data rollouts/round1_scored.jsonl,rollouts/prepass2_round1.jsonl \\
                       --data rollouts/round0_scored.jsonl,rollouts/prepass2_round0.jsonl --out runs/b2_r2

Each --data is ROLLOUTS,PREPASS; the prepass supplies pi_old and pi_ref for that file's tokens, and mu is the file's
own behavior_logprobs, so stale data (round 0 in round 2) is reweighted to the new pi_old by w = min(pi_old/mu, C).
Groups with k = 0 or k = G (zero variance) are dropped: A = 0 there, so they carry no policy-gradient signal.
Defaults from the brief: eps = 0.2, C = 2, beta = 0.02, 2 passes over the round's data.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import load_prompts, make_batch, per_token, rollout_groups  # noqa: E402
from losses.losses import group_advantages, pg_loss  # noqa: E402
from model_utils import Budget, build_policy, pick_device, token_logprobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--prompts", default="rollouts/prompts_train.jsonl")
    ap.add_argument("--data", action="append", required=True, help="ROLLOUTS,PREPASS (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--naive", action="store_true", help="ablation: w = 1 and pi_old = mu")
    ap.add_argument("--init-adapter", default=None, help="start from this adapter (round 2)")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "bf16", "none"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--stack", default="bhaskera", choices=["bhaskera", "plain"],
                    help="who builds the model: the Bhaskera Stack (default) or plain transformers + PEFT")
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--no-std-norm", action="store_true", help="Dr. GRPO: mean-centred advantage only")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--tasks-per-step", type=int, default=4, help="groups per optimizer step (G sequences each)")
    ap.add_argument("--micro-batch", type=int, default=8, help="sequences per forward/backward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU, tiny random model, 2 steps")
    ap.add_argument("--budget-csv", default=None)
    args = ap.parse_args()

    tag = ("naive" if args.naive else "b2") + f" {Path(args.out).name}"
    budget = Budget(None if args.dry_run else args.budget_csv, tag)
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        device = pick_device(args.dry_run)
        prompts = load_prompts(args.prompts)
        groups = []
        for spec in args.data:
            ro, pre = spec.split(",")
            g = rollout_groups(ro, prompts, pre, drop_zero_var=True)
            if args.dry_run:                         # the dry-run prepass covers only a few tasks
                g = [grp for grp in g if grp[0].ref is not None][:4]
            for grp in g:
                for s in grp:
                    if s.old is None and not args.naive:
                        raise ValueError(f"no prepass log-probs for {s.task_id} in {pre}")
                    if s.ref is None:
                        raise ValueError(f"no reference log-probs for {s.task_id} (prepass {pre})")
            print(f"{ro}: {len(g)} groups with signal")
            groups.extend(g)
        max_steps = 2 if args.dry_run else args.max_steps
        if args.dry_run:
            args.tasks_per_step, args.micro_batch = 1, 2

        model = build_policy(args.model, args.quant, args.attn, device, args.dry_run, lora=True, r=args.lora_r,
                             alpha=args.lora_alpha, init_adapter=args.init_adapter, trainable=True, stack=args.stack)
        model.print_trainable_parameters()
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        mask_dtype = torch.float32 if args.dry_run or args.quant == "none" else torch.bfloat16

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
        fields = ["step", "pass", "loss", "pg_loss", "kl", "clip_frac", "mean_w", "trunc_frac", "mean_ratio",
                  "mean_abs_log_rho", "batch_reward", "tokens", "minutes"]
        mf = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
        mw = csv.DictWriter(mf, fieldnames=fields)
        mw.writeheader()

        step = 0
        for p in range(args.passes):
            order = list(range(len(groups)))
            random.shuffle(order)
            for s0 in range(0, len(order), args.tasks_per_step):
                if max_steps and step >= max_steps:
                    break
                sel = [groups[i] for i in order[s0:s0 + args.tasks_per_step]]
                rewards = torch.tensor([[s.reward for s in g] for g in sel])
                A = group_advantages(rewards, std_normalise=not args.no_std_norm)
                seqs = [s for g in sel for s in g]
                adv = {(s.task_id, s.j): A[gi, s.j].item() for gi, g in enumerate(sel) for s in g}
                n_step = sum(len(s.comp_ids) for s in seqs)
                opt.zero_grad(set_to_none=True)
                agg = {k: 0.0 for k in ["loss", "pg_loss", "kl", "clip_frac", "mean_w", "trunc_frac", "mean_ratio",
                                        "mean_abs_log_rho"]}
                for m0 in range(0, len(seqs), args.micro_batch):
                    mb = seqs[m0:m0 + args.micro_batch]
                    batch = make_batch(mb, device, mask_dtype)
                    K = batch["K"]
                    lp = token_logprobs(model, batch)
                    mu = per_token(mb, "mu", K, device)
                    ref = per_token(mb, "ref", K, device)
                    old = mu if args.naive else per_token(mb, "old", K, device)
                    a = torch.tensor([adv[(s.task_id, s.j)] for s in mb], device=device)
                    o = pg_loss(lp, old, mu, ref, a, batch["cmask"], eps=args.eps, C=args.C, beta=args.beta,
                                naive=args.naive)
                    share = batch["cmask"].sum().item() / n_step          # 1 / sum|y_i| over the whole step
                    (o.loss * share).backward()
                    with torch.no_grad():
                        d = ((lp - old).abs() * batch["cmask"]).sum() / batch["cmask"].sum()
                    for k, v in [("loss", o.loss), ("pg_loss", o.pg_loss), ("kl", o.kl), ("clip_frac", o.clip_frac),
                                 ("mean_w", o.mean_w), ("trunc_frac", o.trunc_frac), ("mean_ratio", o.mean_ratio),
                                 ("mean_abs_log_rho", d)]:
                        agg[k] += v.item() * share
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                opt.step()
                row = {"step": step, "pass": p, **{k: round(v, 6) for k, v in agg.items()},
                       "batch_reward": round(rewards.mean().item(), 4), "tokens": n_step,
                       "minutes": round(budget.minutes(), 2)}
                mw.writerow(row)
                mf.flush()
                if step == 0 and not args.naive:
                    print(f"  step 0 check: mean |log pi_theta - log pi_old| = {agg['mean_abs_log_rho']:.2e} "
                          f"(should be ~0: same model as the prepass, before any update)")
                print(f"  step {step} pass {p}: loss {agg['loss']:+.4f}  kl {agg['kl']:.4f}  clip {agg['clip_frac']:.3f}"
                      f"  w {agg['mean_w']:.3f}  trunc {agg['trunc_frac']:.3f}  {budget.minutes():.1f} min", flush=True)
                step += 1
        mf.close()
        model.save_pretrained(str(out / "adapter"))
        (out / "summary.json").write_text(json.dumps({"steps": step, "groups": len(groups),
                                                      "minutes": budget.minutes()}, indent=1))
        print(f"saved adapter -> {out / 'adapter'}  ({budget.minutes():.1f} min)")
        budget.log("ok")
    except BaseException:
        budget.log("failed")
        raise


if __name__ == "__main__":
    main()
