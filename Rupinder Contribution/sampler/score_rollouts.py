"""Fill in `rewards` of a sampler output file with the Lec27 verifier (env/my_env.py).

    python sampler/score_rollouts.py --in rollouts/round0.jsonl --out rollouts/round0_scored.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab" / "tools"))
from _common import load_env, tasks_by_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", default=str(ROOT / "lab" / "env" / "my_env.py"))
    args = ap.parse_args()
    env = load_env(args.env)
    tasks = tasks_by_id()
    n = k = 0
    with open(args.inp, encoding="utf-8") as fi, open(args.out, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            row = json.loads(line)
            task = tasks[row["task_id"]]
            row["rewards"] = [float(env.reward(c, task)[0]) for c in row["completions"]]
            n += len(row["rewards"])
            k += sum(row["rewards"])
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"scored {n} completions, mean reward {k / max(n, 1):.3f} -> {args.out}")


if __name__ == "__main__":
    main()
