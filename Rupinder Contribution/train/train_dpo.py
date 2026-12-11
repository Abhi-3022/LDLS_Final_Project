"""B1: DPO with LoRA / QLoRA on verifier-mined, length-matched pairs (lab/tools/mine_pairs.py).

  round 1:  python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl --out runs/dpo_r1
  round 2:  python train/train_dpo.py --pairs rollouts/pairs_round1.jsonl --rollouts rollouts/round1_scored.jsonl \\
                --init-adapter runs/dpo_r1/adapter --ref init|base --out runs/dpo_r2

Each pair's chosen / rejected text is mapped back to the exact token ids the CPU sampler produced (same prompt ids,
same pruning mask), so DPO conditions on the prompt the completions were sampled from.
pi_ref log-probs are precomputed ONCE at the start of the job, before any update:
    --ref base : adapter disabled (round 1; or the base model as round-2 reference)
    --ref init : the --init-adapter policy (round-2 alternative: the round-1 policy as reference)
beta = 0.1 (the brief does not fix it; Lec26 default).  Logs loss, implicit reward margin, preference accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import load_prompts, make_batch, read_jsonl, rollout_groups  # noqa: E402
from losses.losses import dpo_loss, sequence_logprobs  # noqa: E402
from model_utils import LORA_TARGET_SETS, Budget, build_policy, pick_device, token_logprobs  # noqa: E402


def build_pairs(pairs_path, rollouts_path, prompts):
    by_task = {g[0].task_id: g for g in rollout_groups(rollouts_path, prompts)}
    texts = {}
    for row in read_jsonl(rollouts_path):
        texts[row["task_id"]] = row["completions"]
    out, missing = [], 0
    for p in read_jsonl(pairs_path):
        tid = p["task_id"]
        comps = texts.get(tid, [])
        c, r = p["chosen"][0]["content"], p["rejected"][0]["content"]
        if c not in comps or r not in comps:
            missing += 1
            continue
        out.append((by_task[tid][comps.index(c)], by_task[tid][comps.index(r)]))
    if missing:
        print(f"warning: {missing} pairs not found in {rollouts_path}")
    return out


def seq_logps(model, seqs, device, mask_dtype):
    batch = make_batch(seqs, device, mask_dtype)
    return sequence_logprobs(token_logprobs(model, batch), batch["cmask"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--prompts", default="rollouts/prompts_train.jsonl")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--rollouts", required=True, help="the rollout file the pairs were mined from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--ref", default="base", choices=["base", "init"])
    ap.add_argument("--quant", default="nf4", choices=["nf4", "bf16", "none"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--stack", default="bhaskera", choices=["bhaskera", "plain"],
                    help="who builds the model: the Bhaskera Stack (default) or plain transformers + PEFT")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-targets", default="all", choices=["all", "attn"],
                    help="all = attention + MLP projections (default); attn = q/k/v/o only (analysis Q4 ablation)")
    ap.add_argument("--pairs-per-step", type=int, default=8)
    ap.add_argument("--micro-pairs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU, tiny random model, 2 steps")
    ap.add_argument("--budget-csv", default=None)
    args = ap.parse_args()
    if args.ref == "init" and not args.init_adapter:
        ap.error("--ref init needs --init-adapter")

    budget = Budget(None if args.dry_run else args.budget_csv, f"dpo {Path(args.out).name}")
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        device = pick_device(args.dry_run)
        pairs = build_pairs(args.pairs, args.rollouts, load_prompts(args.prompts))
        max_steps = args.max_steps
        if args.dry_run:
            pairs, max_steps, args.pairs_per_step, args.micro_pairs = pairs[:4], 2, 2, 1
        print(f"{len(pairs)} pairs")
        if not pairs:
            raise SystemExit("no pairs to train on")

        model = build_policy(args.model, args.quant, args.attn, device, args.dry_run, lora=True, r=args.lora_r,
                             alpha=args.lora_alpha, init_adapter=args.init_adapter, trainable=True, stack=args.stack,
                             targets=LORA_TARGET_SETS[args.lora_targets])
        model.print_trainable_parameters()
        mask_dtype = torch.float32 if args.dry_run or args.quant == "none" else torch.bfloat16

        # pi_ref, once, before any update
        model.eval()
        ref = {}
        with torch.no_grad():
            for i in range(0, len(pairs), args.micro_pairs):
                chunk = pairs[i:i + args.micro_pairs]
                seqs = [c for c, _ in chunk] + [r for _, r in chunk]
                if args.ref == "base":
                    with model.disable_adapter():
                        lp = seq_logps(model, seqs, device, mask_dtype).cpu()
                else:
                    lp = seq_logps(model, seqs, device, mask_dtype).cpu()
                n = len(chunk)
                for k, (c, r) in enumerate(chunk):
                    ref[id(c), id(r)] = (lp[k].item(), lp[n + k].item())
        print(f"reference log-probs ({args.ref}) for {len(ref)} pairs: {budget.minutes():.1f} min")

        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
        mf = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
        mw = csv.DictWriter(mf, fieldnames=["step", "epoch", "loss", "margin", "accuracy", "chosen_reward",
                                            "rejected_reward", "minutes"])
        mw.writeheader()
        step = 0
        for ep in range(args.epochs):
            order = list(range(len(pairs)))
            random.shuffle(order)
            for s0 in range(0, len(order), args.pairs_per_step):
                if max_steps and step >= max_steps:
                    break
                sel = [pairs[i] for i in order[s0:s0 + args.pairs_per_step]]
                opt.zero_grad(set_to_none=True)
                agg = {"loss": 0.0, "margin": 0.0, "accuracy": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
                for m0 in range(0, len(sel), args.micro_pairs):
                    mb = sel[m0:m0 + args.micro_pairs]
                    n = len(mb)
                    lp = seq_logps(model, [c for c, _ in mb] + [r for _, r in mb], device, mask_dtype)
                    rc = torch.tensor([ref[id(c), id(r)][0] for c, r in mb], device=device)
                    rr = torch.tensor([ref[id(c), id(r)][1] for c, r in mb], device=device)
                    o = dpo_loss(lp[:n], lp[n:], rc, rr, beta=args.beta)
                    share = n / len(sel)
                    (o.loss * share).backward()
                    for k in agg:
                        agg[k] += getattr(o, k).item() * share
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                opt.step()
                mw.writerow({"step": step, "epoch": ep, **{k: round(v, 6) for k, v in agg.items()},
                             "minutes": round(budget.minutes(), 2)})
                mf.flush()
                print(f"  step {step} epoch {ep}: loss {agg['loss']:.4f}  margin {agg['margin']:+.4f}  "
                      f"acc {agg['accuracy']:.2f}  {budget.minutes():.1f} min", flush=True)
                step += 1
        mf.close()
        model.save_pretrained(str(out / "adapter"))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() and not args.dry_run else None
        (out / "summary.json").write_text(json.dumps({"steps": step, "pairs": len(pairs), "minutes": budget.minutes(),
                                                      "lora_targets": args.lora_targets, "trainable_params": n_train,
                                                      "peak_gpu_mib": peak}, indent=1))
        print(f"saved adapter -> {out / 'adapter'}  ({budget.minutes():.1f} min)")
        budget.log("ok")
    except BaseException:
        budget.log("failed")
        raise


if __name__ == "__main__":
    main()
