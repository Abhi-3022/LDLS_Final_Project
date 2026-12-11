"""Held-out evaluation table: pass@1 and pass@8 with the unbiased estimator (Chen et al., 2021; Lec27):
    pass@k = E_x [ 1 - C(n - c, k) / C(n, k) ]      n samples per task, c of them correct

    python eval/pass_at_k.py --run base eval/heldout_base_scored.jsonl --run dpo_r1 eval/heldout_dpo_r1_scored.jsonl ...
Writes results/heldout_table.csv and prints the table (overall and per tier).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab" / "env"))
from sqlkit import load_tasks  # noqa: E402


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", metavar=("NAME", "SCORED"), required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "heldout_table.csv"))
    args = ap.parse_args()
    tier = {t["task_id"]: t["tier"] for t in load_tasks()}
    rows = []
    for name, path in args.run:
        per = defaultdict(list)
        n_tasks, mean_len = 0, []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            n = len(r["rewards"])
            c = sum(1 for x in r["rewards"] if x > 0.5)
            per["all"].append((n, c))
            per[f"tier{tier[r['task_id']]}"].append((n, c))
            n_tasks += 1
            mean_len.extend(len(t) for t in r["token_ids"])
        row = {"model": name, "tasks": n_tasks, "samples_per_task": per["all"][0][0],
               "mean_completion_tokens": round(sum(mean_len) / len(mean_len), 1)}
        for key in ["all", "tier1", "tier2", "tier3", "tier4"]:
            if per[key]:
                for k in (1, 8):
                    row[f"pass@{k}_{key}"] = round(sum(pass_at_k(n, c, k) for n, c in per[key]) / len(per[key]), 4)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'model':<16}{'pass@1':>8}{'pass@8':>8}   pass@1 by tier 1/2/3/4        tokens")
    for r in rows:
        tiers = " / ".join(f"{r.get(f'pass@1_tier{t}', float('nan')):.2f}" for t in range(1, 5))
        print(f"{r['model']:<16}{r['pass@1_all']:>8.3f}{r['pass@8_all']:>8.3f}   {tiers:<28}{r['mean_completion_tokens']:>7}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
