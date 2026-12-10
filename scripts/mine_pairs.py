"""DPO pairs from a rollout file, with token ids (selection rule = lab/tools/mine_pairs.py).

    python scripts/mine_pairs.py --rollouts runs/round0/rollouts.jsonl --tag r0 --out runs/round0/pairs.jsonl

Also runs the lab's own mine_pairs.py on the same rollouts and checks that both produce the same
(chosen, rejected) texts, so the pairs really are "mined by Lec27/lab/tools/mine_pairs.py".
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import data as D, paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs-per-task", type=int, default=2)
    ap.add_argument("--max-len-ratio", type=float, default=1.5)
    args = ap.parse_args()
    rows = D.read_jsonl(args.rollouts)
    pairs, stats = D.mine_pairs(rows, args.tag, args.pairs_per_task, args.max_len_ratio)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p) + "\n" for p in pairs))

    # cross-check with the lab tool (it re-scores with the verifier; texts must agree)
    lab_out = out.with_name(out.stem + ".lab.jsonl")
    cmd = [sys.executable, str(paths.LAB_TOOLS / "mine_pairs.py"), "--env", str(paths.ENV_FILE), "--rollouts",
           args.rollouts, "--split", "all", "--pairs-per-task", str(args.pairs_per_task),
           "--max-len-ratio", str(args.max_len_ratio), "--out", str(lab_out)]
    lab_log = subprocess.run(cmd, capture_output=True, text=True)
    lab = D.read_jsonl(lab_out) if lab_out.exists() else []
    by_task = {r["task_id"]: r for r in rows}
    ours = {(p["task_id"], by_task[p["task_id"]]["completions"][p["chosen_g"]],
             by_task[p["task_id"]]["completions"][p["rejected_g"]]) for p in pairs}
    theirs = {(p["task_id"], p["chosen"][0]["content"], p["rejected"][0]["content"]) for p in lab}
    stats["lab_tool_pairs"] = len(lab)
    stats["identical_to_lab_tool"] = ours == theirs
    stats["mean_chars_chosen"] = sum(p["chosen_chars"] for p in pairs) / max(1, len(pairs))
    stats["mean_chars_rejected"] = sum(p["rejected_chars"] for p in pairs) / max(1, len(pairs))
    stats["lab_tool_report"] = lab_log.stdout.strip().splitlines()
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
