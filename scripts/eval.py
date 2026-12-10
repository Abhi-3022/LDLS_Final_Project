"""Held-out evaluation on CPU: 16 samples per task, pass@1 and pass@8 (unbiased estimator).

    python scripts/eval.py --name base
    python scripts/eval.py --name b2_r1 --lora runs/r1_b2/adapter.gguf
    python scripts/eval.py --table                      # results/eval/table.md + table.tex

Sampling is the same mu-defining configuration as training rollouts (T=1, no truncation), with the
Q4_K_M base (+ GGUF LoRA adapter).  Writes results/eval/<name>.json and the rollouts under runs/eval_<name>.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths  # noqa: E402,F401  (puts lab/env on sys.path)
from rl.passk import mean_pass_at_k  # noqa: E402
import sqlkit  # noqa: E402

ORDER = ["base", "dpo_r1", "b2_r1", "naive_r1", "dpo_r2", "b2_r2", "dpo_r2_refbase",   # required + own ablation
         "kto_r1", "kto_r1_nozv", "dpo_r3", "b2_r3",                                                  # bonus: KTO, third round
         "base_3b", "dpo_r1_3b", "b2_r1_3b"]                                           # bonus: Llama-3.2-3B + QLoRA


def evaluate(name: str, lora: str | None, split: str, n: int, threads: int, seed: int, model: str | None = None,
             tokenizer: str | None = None) -> dict:
    out_dir = ROOT / "runs" / f"eval_{name}"
    cmd = [sys.executable, str(ROOT / "scripts" / "sample.py"), "--split", split, "-G", str(n), "--out", str(out_dir),
           "--seed", str(seed), "--threads", str(threads), "--round", "-1", "--tasks-per-batch", "2"]
    if lora:
        cmd += ["--lora", lora]
    if model:                     # bonus 3B: the 3B Q4_K_M GGUF (with --tokenizer models/hf/Llama-3.2-3B-Instruct)
        cmd += ["--model", model]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    rows = [json.loads(l) for l in (out_dir / "rollouts.jsonl").read_text().splitlines()]
    tasks = {t["task_id"]: t for t in sqlkit.load_tasks()}
    counts = [(len(r["rewards"]), int(sum(x > 0 for x in r["rewards"]))) for r in rows]
    by_tier = defaultdict(list)
    by_tpl = defaultdict(list)
    for r, c in zip(rows, counts):
        by_tier[tasks[r["task_id"]]["tier"]].append(c)
        by_tpl[tasks[r["task_id"]]["template_id"]].append(c)
    res = {"name": name, "lora": lora, "model": model or str(paths.GGUF_Q4), "split": split, "tasks": len(rows), "samples_per_task": n, "seed": seed,
           "pass@1": mean_pass_at_k(counts, 1), "pass@8": mean_pass_at_k(counts, 8),
           "pass@1_by_tier": {str(t): mean_pass_at_k(c, 1) for t, c in sorted(by_tier.items())},
           "pass@8_by_tier": {str(t): mean_pass_at_k(c, 8) for t, c in sorted(by_tier.items())},
           "pass@1_by_template": {t: mean_pass_at_k(c, 1) for t, c in sorted(by_tpl.items())},
           "format_ok": sum(e != "no ```sql block" for r in rows for e in r["verifier_errors"]) /
                        sum(len(r["verifier_errors"]) for r in rows),
           "mean_completion_tokens": sum(len(t) for r in rows for t in r["token_ids"]) /
                                     sum(len(r["token_ids"]) for r in rows)}
    dst = ROOT / "results" / "eval" / f"{name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=2))
    return res


def table() -> None:
    rows = []
    for name in ORDER:
        p = ROOT / "results" / "eval" / f"{name}.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
    md = ["| model | pass@1 | pass@8 | " + " | ".join(f"pass@1 tier {t}" for t in rows[0]["pass@1_by_tier"]) + " |",
          "|---|---|---|" + "---|" * len(rows[0]["pass@1_by_tier"])]
    tex = []
    for r in rows:
        md.append(f"| {r['name']} | {r['pass@1']:.3f} | {r['pass@8']:.3f} | " +
                  " | ".join(f"{v:.3f}" for v in r["pass@1_by_tier"].values()) + " |")
        tex.append(f"{r['name'].replace('_', '-')} & {r['pass@1']:.3f} & {r['pass@8']:.3f} \\\\")
    (ROOT / "results" / "eval" / "table.md").write_text("\n".join(md) + "\n")
    (ROOT / "results" / "eval" / "table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--split", default="heldout")
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default=None, help="GGUF base (default: the 1B Q4_K_M)")
    ap.add_argument("--tokenizer", default=None, help="HF dir of the model (default: the 1B)")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
        return
    r = evaluate(a.name, a.lora, a.split, a.n, a.threads, a.seed, a.model, a.tokenizer)
    print(json.dumps({k: r[k] for k in ("name", "pass@1", "pass@8", "pass@1_by_tier", "format_ok")}, indent=2))


if __name__ == "__main__":
    main()
