"""C5, GPU side: the merged HF model (base bf16 + LoRA adapter, merged) on the same prompts as the GGUF side.

  python train/c5_hf.py --adapter runs/b2_r1/adapter --out runs/c5/hf_b2.jsonl

  1. greedy outputs (up to 384 new tokens) on the first --n prompts of --prompts, plain prompt (no pruning), in the
     sampler's row format (token_ids include the end-of-turn token), for scripts/c5 comparison with
     a1_sampler --greedy --lora on the Q4_K_M base;
  2. perplexity of the merged model on the first 20 stored round-0 completions (the same set, the same prompts and
     pruning mask as the GGUF replay  a1_sampler --rescore ... --lora), written to <out>.ppl.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_prompts, make_batch, read_jsonl, rollout_groups  # noqa: E402
from model_utils import Budget, build_policy, pick_device, token_logprobs  # noqa: E402

EOT_IDS = [128001, 128008, 128009]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--adapter", required=True, help="PEFT adapter dir, or 'none' for the base-model control")
    ap.add_argument("--prompts", default="rollouts/prompts_a2.jsonl", help="greedy prompts (first --n)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ppl-rollouts", default="rollouts/round0_scored.jsonl")
    ap.add_argument("--ppl-prompts", default="rollouts/prompts_train.jsonl")
    ap.add_argument("--ppl-n", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stack", default="bhaskera", choices=["bhaskera", "plain"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget-csv", default=None)
    args = ap.parse_args()
    budget = Budget(None if args.dry_run else args.budget_csv, f"c5 merged-HF {'base' if args.adapter == 'none' else Path(args.adapter).parent.name}")
    try:
        device = pick_device(args.dry_run)
        use_lora = args.adapter != "none"
        model = build_policy(args.model, "bf16", "sdpa", device, args.dry_run, lora=use_lora,
                             init_adapter=args.adapter if use_lora else None, trainable=False, stack=args.stack)
        if use_lora:
            model = model.merge_and_unload()           # merged HF model (C5)
        model.eval()
        n = 2 if args.dry_run else args.n
        max_new = 8 if args.dry_run else args.max_new

        prompts = read_jsonl(args.prompts)[:n]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for p in prompts:
                ids = torch.tensor([p["prompt_token_ids"]], device=device)
                with torch.no_grad():
                    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                                         do_sample=False, eos_token_id=EOT_IDS, pad_token_id=128004)
                toks = gen[0, ids.shape[1]:].tolist()
                f.write(json.dumps({"task_id": p["task_id"], "token_ids": [toks], "model": "merged-hf",
                                    "adapter": args.adapter}) + "\n")
        print(f"greedy outputs for {len(prompts)} prompts -> {args.out}")

        # perplexity on the stored round-0 completions, with the sampler's prompts and pruning mask
        seqs = []
        for g in rollout_groups(args.ppl_rollouts, load_prompts(args.ppl_prompts)):
            for s in g:
                if len(seqs) < (2 if args.dry_run else args.ppl_n):
                    seqs.append(s)
        tot, ntok = 0.0, 0
        mask_dtype = torch.float32 if args.dry_run else torch.bfloat16
        for i in range(0, len(seqs), 4):
            b = make_batch(seqs[i:i + 4], device, mask_dtype)
            with torch.no_grad():
                lp = token_logprobs(model, b)
            tot += lp.sum().item()
            ntok += int(b["cmask"].sum().item())
        ppl = {"adapter": args.adapter, "completions": len(seqs), "tokens": ntok,
               "mean_logprob": tot / ntok, "perplexity": math.exp(-tot / ntok)}
        Path(args.out).with_suffix(".ppl.json").write_text(json.dumps(ppl, indent=1))
        print(json.dumps(ppl))
        budget.log("ok")
    except BaseException:
        budget.log("failed")
        raise


if __name__ == "__main__":
    main()
