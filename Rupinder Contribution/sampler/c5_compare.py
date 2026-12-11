"""C5: compare greedy outputs of the GGUF adapter (Q4_K_M base + LoRA, llama.cpp) with the merged HF model.

    python sampler/c5_compare.py --gguf runs/c5/gguf_b2.jsonl --hf runs/c5/hf_b2.jsonl \
        --gguf-ppl <number printed by the GGUF replay> --hf-ppl runs/c5/hf_b2.ppl.json

Agreement: exact same output tokens; also the share of identical leading tokens, and whether the verifier gives
both outputs the same reward (the decision that matters for training data).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab" / "tools"))


def strip_eot(t):
    return [x for x in t if x not in (128001, 128008, 128009)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--gguf-ppl", type=float, default=None)
    ap.add_argument("--hf-ppl", default=None, help="the .ppl.json written by train/c5_hf.py")
    ap.add_argument("--tokenizer", default=str(ROOT / "models" / "Llama-3.2-1B-Instruct"))
    args = ap.parse_args()
    from _common import load_env, tasks_by_id
    from transformers import AutoTokenizer
    env, tasks = load_env(str(ROOT / "lab" / "env" / "my_env.py")), tasks_by_id()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    g = {r["task_id"]: strip_eot(r["token_ids"][0]) for r in map(json.loads, open(args.gguf, encoding="utf-8"))}
    h = {r["task_id"]: strip_eot(r["token_ids"][0]) for r in map(json.loads, open(args.hf, encoding="utf-8"))}
    ids = [t for t in h if t in g]
    exact = prefix = same_reward = 0.0
    for t in ids:
        a, b = g[t], h[t]
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        exact += a == b
        prefix += k / max(len(a), len(b), 1)
        ra = env.reward(tok.decode(a), tasks[t])[0]
        rb = env.reward(tok.decode(b), tasks[t])[0]
        same_reward += ra == rb
        print(f"  {t}: {'identical' if a == b else f'first {k} of {max(len(a), len(b))} tokens agree'}"
              f"   reward gguf {ra:.0f} / hf {rb:.0f}")
    n = len(ids)
    print(f"\nC5 greedy agreement on {n} prompts: identical outputs {exact / n:.0%}, "
          f"mean identical leading tokens {prefix / n:.0%}, same verifier reward {same_reward / n:.0%}")
    if args.hf_ppl:
        hp = json.load(open(args.hf_ppl))["perplexity"]
        print(f"perplexity on the same 20 round-0 completions: merged HF {hp:.4f}"
              + (f"   GGUF + LoRA {args.gguf_ppl:.4f}" if args.gguf_ppl else ""))


if __name__ == "__main__":
    main()
