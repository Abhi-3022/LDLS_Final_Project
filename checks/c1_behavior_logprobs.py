"""C1. Behaviour log-probs: teacher-forced rescoring of 20 stored completions in llama.cpp (same settings)
matches behavior_logprobs within 1e-3 per token.

    python checks/c1_behavior_logprobs.py --run runs/round0

Two rescorings of the same 20 completions (the first 20 of the run's first batch):

(a) REPLAY (the pass/fail check).  rl-sampler --mode replay re-runs the sampler's exact schedule --
    same tasks per batch, same G sequences, same prefix sharing, same decode batches, same threads --
    but feeds the stored tokens instead of sampling.  This is teacher forcing under the same
    settings, and it verifies that behavior_logprobs[t] = log softmax(logits/T)[y_t] of the logits
    the token was actually drawn from, i.e. exactly log mu for the importance weights.

(b) ONE-PASS rescoring (reported, not required to pass).  Prompt + completion prefilled in one batch.
    On this CPU build it does NOT match to 1e-3: llama.cpp's CPU kernels are not batch-invariant
    for Q4_K_M (a 1-row decode and an n-row prefill give different logits, and in a unified KV cache
    the other sequences' cells change the attention reduction order); the int8 activation
    quantisation of the Q4_K matmuls amplifies these rounding differences.  We measured the same
    effect at a smaller size for Q8_0 and F16 and found F16 exactly invariant once llamafile and
    flash attention are off (see README, "C1").  So mu is the distribution the tokens were drawn
    from in their batch; one-pass rescoring is a different (nearby) distribution.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths, rollouts  # noqa: E402

N_CHECK = 20
TOL = 1e-3


def flags_from_stats(s: dict) -> list[str]:
    f = []
    if not s.get("flash_attn", True):
        f.append("--no-fa")
    if not s.get("repack", True):
        f.append("--no-repack")
    if s.get("lora"):
        f += ["--lora", s["lora"], "--lora-scale", str(s.get("lora_scale", 1.0))]
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/round0", help="a scripts/sample.py output directory (shared mode)")
    args = ap.parse_args()
    run = ROOT / args.run
    stats = json.loads((run / "sample.stats.json").read_text())
    s = stats["sampler"]
    assert s["mode"] == "shared", "C1 replays a shared-mode run"
    B, G, T = int(s["tasks_per_batch"]), int(s["G"]), int(s["threads"])
    jobs = rollouts.read_jsonl(run / "sample.jobs.jsonl")[:B]                      # the first batch
    rows = {r["task_id"]: r for r in rollouts.read_jsonl(run / "rollouts.jsonl")}
    model = s["model_file"]
    work = run / "c1"
    work.mkdir(exist_ok=True)

    # (a) replay the first batch
    rj = work / "replay.jobs.jsonl"
    rj.write_text("".join(json.dumps({**j, "forced": rows[j["id"]]["token_ids"]}) + "\n" for j in jobs))
    ro = work / "replay.out.jsonl"
    cmd = [str(paths.SAMPLER), "-m", model, "--jobs", str(rj), "--out", str(ro), "--mode", "replay", "-G", str(G),
           "-t", str(T), "--tasks-per-batch", str(B), "--max-new", str(s["max_new_tokens"]),
           "--temp", str(s["temperature"])] + flags_from_stats(s)
    subprocess.run(rollouts.pin_prefix(T) + cmd, check=True, stderr=subprocess.DEVNULL)
    rep = {r["id"]: r for r in rollouts.read_jsonl(ro)}

    checked = []          # (id, g) of the first 20 completions
    for j in jobs:
        for g in range(G):
            if len(checked) < N_CHECK:
                checked.append((j["id"], g))
    da = [np.abs(np.array(rep[i]["behavior_logprobs"][g]) - np.array(rows[i]["behavior_logprobs"][g])) for i, g in checked]
    same_tokens = all(rep[i]["token_ids"][g] == rows[i]["token_ids"][g] for i, g in checked)
    a_max = float(max(d.max() for d in da))

    # (b) one-pass teacher-forced rescoring of the same completions
    oj = [{"id": f"{i}#{g}", "prompt_ids": rows[i]["prompt_ids"], "token_ids": rows[i]["token_ids"][g]} for i, g in checked]
    res = rollouts.run_sampler(oj, work, mode="rescore", threads=T, model=Path(model), tag="onepass",
                               extra_args=flags_from_stats(s))
    one = {r["id"]: r["logprobs"] for r in rollouts.read_jsonl(res["out"])}
    db = [np.abs(np.array(one[f"{i}#{g}"]) - np.array(rows[i]["behavior_logprobs"][g])) for i, g in checked]
    allb = np.concatenate(db)
    first_tok = np.array([d[0] for d in db])

    out = {"check": "C1 behaviour log-probs", "run": args.run, "completions": len(checked),
           "tokens": int(sum(len(d) for d in da)), "tolerance": TOL,
           "replay": {"max_abs_diff": a_max, "tokens_identical": same_tokens, "pass": a_max <= TOL and same_tokens},
           "one_pass": {"max_abs_diff": float(allb.max()), "mean_abs_diff": float(allb.mean()),
                        "median_abs_diff": float(np.median(allb)), "p99_abs_diff": float(np.quantile(allb, 0.99)),
                        "frac_tokens_over_tol": float((allb > TOL).mean()),
                        "first_token_max_abs_diff": float(first_tok.max()),
                        "completions_within_tol": int(sum(d.max() <= TOL for d in db))},
           "sampler": s}
    out["pass"] = out["replay"]["pass"]
    run_name = "" if run.resolve() == (ROOT / "runs" / "round0").resolve() else "_" + "_".join(run.parts[-2:])
    dst = ROOT / "results" / "checks" / f"c1{run_name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    print(f"C1 (a) replay   : {len(checked)} completions, {out['tokens']} tokens, max |dlogp| = {a_max:.2e}, "
          f"tokens identical = {same_tokens}  -> {'PASS' if out['replay']['pass'] else 'FAIL'}")
    o = out["one_pass"]
    print(f"C1 (b) one-pass : max {o['max_abs_diff']:.2e}  mean {o['mean_abs_diff']:.2e}  median {o['median_abs_diff']:.2e}  "
          f"tokens > 1e-3: {100 * o['frac_tokens_over_tol']:.1f}%  first-token max {o['first_token_max_abs_diff']:.1e}  (reported)")
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
