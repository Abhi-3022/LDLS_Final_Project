"""Part A comparison table: naive vs A1 vs A1+A2 (structure-aware pruning) on the same tasks.

    python sampler/compare_a2.py --run naive results/a2_naive.json rollouts/a2_naive_scored.jsonl \
                                 --run a1 results/a2_a1.json rollouts/a2_a1_scored.jsonl \
                                 --run a1prune results/a2_prune.json rollouts/a2_prune_scored.jsonl

Prints rollouts per hour, prefill tokens per task, decode tokens/s, peak RSS, attended prompt KV per sequence,
and mean reward overall and per tier; writes results/part_a_table.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab" / "env"))
from sqlkit import load_tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=3, action="append", metavar=("NAME", "STATS", "SCORED"), required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "part_a_table.csv"))
    args = ap.parse_args()
    tier = {t["task_id"]: t["tier"] for t in load_tasks()}
    rows = []
    for name, stats, scored in args.run:
        st = json.load(open(stats, encoding="utf-8"))
        by_tier, allr = defaultdict(list), []
        zero, zero_tier, n_tier = 0, defaultdict(int), defaultdict(int)
        for line in open(scored, encoding="utf-8"):
            r = json.loads(line)
            by_tier[tier[r["task_id"]]].extend(r["rewards"])
            allr.extend(r["rewards"])
            k, G = sum(1 for x in r["rewards"] if x > 0.5), len(r["rewards"])
            n_tier[tier[r["task_id"]]] += 1
            if k in (0, G):                       # all wrong or all right: zero gradient
                zero += 1
                zero_tier[tier[r["task_id"]]] += 1
        row = {
            "run": name, "tasks": st["tasks"], "rollouts_per_hour": round(st["rollouts_per_hour"]),
            "prefill_tokens_per_task": round(st["prefill_tokens_per_task"], 1),
            "decode_tokens_per_s": round(st["decode_tokens_per_s"], 1), "peak_rss_mb": round(st["peak_rss_mb"]),
            "attended_prompt_tokens_per_seq": round(st.get("mean_attended_prompt_tokens_per_seq", 0), 1),
            "attended_prompt_kv_mib_per_seq": round(st.get("mean_attended_prompt_kv_mib_per_seq", 0), 2),
            "mean_reward": round(sum(allr) / len(allr), 3),
            "zero_grad_frac": round(zero / max(sum(n_tier.values()), 1), 3),
        }
        for t in sorted(by_tier):
            row[f"reward_tier{t}"] = round(sum(by_tier[t]) / len(by_tier[t]), 3)
        for t in sorted(by_tier):
            row[f"zero_grad_tier{t}"] = round(zero_tier[t] / n_tier[t], 3)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in keys))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
