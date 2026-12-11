"""Analysis Q2 (staleness): effective sample size of rollout data under a later policy.

Sequence-level weights  W_i = prod_t pi_old(y_t) / mu(y_t),   ESS = (sum W)^2 / sum W^2,   reported as ESS / N.
For comparison, the per-token truncated weights the B2 loss actually uses, w_t = min(pi_old / mu, C), and their ESS.

    python analysis/ess.py   (defaults: the three prepass files of this project)  -> results/ess.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = [
    ("round0 data, pi_old = base (round 1)", "rollouts/round0_scored.jsonl", "rollouts/prepass1_round0.jsonl"),
    ("round0 data (stale), pi_old = B2-r1 (round 2)", "rollouts/round0_scored.jsonl", "rollouts/prepass2_round0.jsonl"),
    ("round1 data (fresh, mu = DPO-r1), pi_old = B2-r1", "rollouts/round1_scored.jsonl", "rollouts/prepass2_round1.jsonl"),
]


def load(rollouts, prepass, keep_only):
    ro = {r["task_id"]: r for r in map(json.loads, open(ROOT / rollouts, encoding="utf-8"))}
    seq, tok = [], []
    for line in open(ROOT / prepass, encoding="utf-8"):
        q = json.loads(line)
        r = ro[q["task_id"]]
        k = sum(v > 0.5 for v in r["rewards"])
        if keep_only and k in (0, len(r["rewards"])):
            continue
        for old, mu in zip(q["old_logprobs"], r["behavior_logprobs"]):
            d = np.array(old) - np.array(mu)
            seq.append(d.sum())
            tok.append(d)
    return np.array(seq), np.concatenate(tok)


def ess_frac(logw):
    w = np.exp(logw - logw.max())
    return (w.sum() ** 2 / (w ** 2).sum()) / len(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "ess.csv"))
    args = ap.parse_args()
    rows = []
    for name, ro, pre in DEFAULT:
        for keep in (False, True):
            logW, d = load(ro, pre, keep)
            wt = np.minimum(np.exp(d), args.C)
            rows.append({"data": name, "subset": "keep set (0<k<G)" if keep else "all", "N": len(logW),
                         "seq_ESS": round(ess_frac(logW) * len(logW), 1), "seq_ESS_frac": round(ess_frac(logW), 4),
                         "median_seq_logW": round(float(np.median(logW)), 2),
                         "mean_token_log_ratio": round(float(d.mean()), 4),
                         "token_trunc_ESS_frac": round(float(wt.sum() ** 2 / (wt ** 2).sum() / len(wt)), 3)})
            r = rows[-1]
            print(f"{name:50s} {r['subset']:17s} N={r['N']:5d}  ESS/N={r['seq_ESS_frac']:.4f} (ESS={r['seq_ESS']})"
                  f"  median log W={r['median_seq_logW']:+.2f}  token-truncated ESS/N={r['token_trunc_ESS_frac']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
