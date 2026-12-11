"""Write prompts.jsonl (one rendered prompt per task) for the sampler.

    python sampler/make_prompts.py --split train --out rollouts/prompts_train.jsonl
    python sampler/make_prompts.py --split train --per-template 2 --out rollouts/prompts_a2.jsonl

Each line: task_id, prompt (chat text), prompt_token_ids (HF tokenizer; the sampler checks that llama.cpp
tokenizes the prompt to exactly these ids), and for A2 option (b): tables_kept and evict_spans (token spans
[start, end) of the schema tables the question does not need, chosen from the question text only).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prune import evict_spans, select_tables, table_token_spans  # noqa: E402
from render import DEFAULT_TOKENIZER, load_tokenizer, render_prompt_text  # noqa: E402
from sqlkit import load_tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fewshot", action="store_true", help="add the few-shot block (sampler/fewshot.py) to the system prompt")
    ap.add_argument("--per-template", type=int, default=None, help="keep only the first N tasks of each template")
    args = ap.parse_args()
    tok = load_tokenizer(args.tokenizer)
    tasks = load_tasks(None if args.split == "all" else args.split)
    if args.per_template:
        seen = Counter()
        kept = []
        for t in tasks:
            if seen[t["template_id"]] < args.per_template:
                kept.append(t)
                seen[t["template_id"]] += 1
        tasks = kept
    if args.limit:
        tasks = tasks[: args.limit]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for t in tasks:
            text = render_prompt_text(t, tok, fewshot=args.fewshot)
            ids, spans = table_token_spans(text, tok)
            keep = select_tables(t["question"])
            f.write(json.dumps({
                "task_id": t["task_id"], "prompt_version": "fewshot" if args.fewshot else "plain",
                "prompt": text, "prompt_token_ids": ids,
                "tables_kept": keep, "evict_spans": evict_spans(spans, keep),
            }, ensure_ascii=False) + "\n")
    print(f"wrote {len(tasks)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
