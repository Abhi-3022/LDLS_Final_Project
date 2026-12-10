"""Analysis questions 1-3 and the required plots (runs on whatever results exist; skips the rest).

    python scripts/analysis.py        -> results/analysis.json, plots/*.png

Q1  quantisation as off-policyness: histogram of per-token log(pi_old / mu) at round 0, fraction truncated at C
Q2  staleness: ESS of round-0 data under the round-1 policy, W_i = prod_t pi_old/mu, reported as a fraction of N
Q3  DPO vs B2 data efficiency: completions each method actually learns from
plots: rollouts/hour (naive vs A1 vs A1+A2); log(pi_old/mu) histogram; training curves (DPO loss, margin,
       accuracy; B2 clip fraction, mean w, KL); mean train reward and zero-variance fraction per round; ESS;
       held-out pass@1 / pass@8 table (results/eval/table.md via scripts/eval.py --table).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import data as D  # noqa: E402

PLOTS = ROOT / "plots"
RES = ROOT / "results"
# fixed categorical order (reference palette slots 1-4: blue, orange, aqua, yellow); text stays in text inks
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
C_TRUNC = 2.0


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                         "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
    return plt


def load(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def jsonl(p):
    p = ROOT / p
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else None


def q1(out, plt):
    import torch
    pre, ro = ROOT / "runs/round0/prepass_base.pt", jsonl("runs/round0/rollouts.jsonl")
    if not pre.exists() or ro is None:
        return
    lp = torch.load(pre)["logprobs"]
    d = []
    for r in ro:
        for g, mu in enumerate(r["behavior_logprobs"]):
            d.append(lp[D.key("r0", r["task_id"], g)]["old"].numpy() - np.array(mu))
    d = np.concatenate(d)
    out["q1"] = {"tokens": int(d.size), "mean": float(d.mean()), "std": float(d.std()), "mean_abs": float(np.abs(d).mean()),
                 "quantiles": {q: float(np.quantile(d, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
                 "frac_truncated_at_C": float((d > math.log(C_TRUNC)).mean()),
                 "frac_abs_gt_0.2": float((np.abs(d) > math.log(1.2)).mean())}
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.hist(np.clip(d, -3, 3), bins=200, color=C1, log=True)
    ax.axvline(math.log(C_TRUNC), color=INK2, ls="--", lw=1)
    ax.text(math.log(C_TRUNC) + 0.05, ax.get_ylim()[1] * 0.3, f"log C = log 2\n{100 * out['q1']['frac_truncated_at_C']:.2f}% truncated",
            color=INK, fontsize=8)
    ax.set_xlabel("per-token log(pi_old / mu)  (bf16 HF vs Q4_K_M llama.cpp, round 0; clipped to ±3)")
    ax.set_ylabel("tokens (log scale)")
    ax.set_title("Quantisation as off-policyness", color=INK, loc="left")
    fig.savefig(PLOTS / "q1_log_ratio_hist.png")
    plt.close(fig)


def ess(logw):
    m = logw.max()
    w = np.exp(logw - m)
    return float(w.sum() ** 2 / (w ** 2).sum())


def q2(out, plt):
    import torch
    pre, ro = ROOT / "runs/round1/prepass_r1.pt", jsonl("runs/round0/rollouts.jsonl")
    pre0 = ROOT / "runs/round0/prepass_base.pt"
    if not pre.exists() or ro is None:
        return
    lp = torch.load(pre)["logprobs"]
    lp0 = torch.load(pre0)["logprobs"] if pre0.exists() else None
    seq_w, seq_w0, tok_w = [], [], []
    for r in ro:
        for g, mu in enumerate(r["behavior_logprobs"]):
            k = D.key("r0", r["task_id"], g)
            if k not in lp:
                continue
            dl = lp[k]["old"].numpy() - np.array(mu)
            seq_w.append(dl.sum())
            tok_w.append(np.minimum(np.exp(dl), C_TRUNC))
            if lp0 is not None:
                seq_w0.append((lp0[k]["old"].numpy() - np.array(mu)).sum())
    seq_w = np.array(seq_w)
    tw = np.concatenate(tok_w)
    n = len(seq_w)
    out["q2"] = {"N": n, "ess_round0_under_round1_frac": ess(seq_w) / n,
                 "ess_round0_under_base_frac": (ess(np.array(seq_w0)) / n) if seq_w0 else None,
                 "per_token_truncated_w": {"mean": float(tw.mean()), "frac_truncated": float((tw >= C_TRUNC).mean()),
                                            "min": float(tw.min())}}
    # ESS as tasks of increasing length are included: sequence weights collapse with length
    fig, ax = plt.subplots(figsize=(5.2, 3))
    vals = {"round-0 data under round-1 policy": out["q2"]["ess_round0_under_round1_frac"]}
    if out["q2"]["ess_round0_under_base_frac"] is not None:
        vals["round-0 data under base (quantisation only)"] = out["q2"]["ess_round0_under_base_frac"]
    bars = ax.barh(list(vals), list(vals.values()), color=[C1, C3][: len(vals)], height=0.5)
    for b, v in zip(bars, vals.values()):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{100 * v:.1f}% of N", va="center", color=INK, fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("sequence-level ESS / N")
    ax.set_title("Effective sample size of stale data", color=INK, loc="left")
    fig.savefig(PLOTS / "q2_ess.png")
    plt.close(fig)


def q3(out):
    rows = {}
    for name in ("r1_dpo", "r1_b2", "r1_naive", "r2_dpo", "r2_b2", "r1_kto", "r3_dpo", "r3_b2"):
        s = load(f"runs/{name}/summary.json")
        if s:
            rows[name] = {k: s.get(k) for k in ("completions_learned_from", "pairs", "groups_trained",
                                                 "zero_variance_groups", "groups_total", "desirable", "undesirable")}
    r0 = jsonl("runs/round0/rollouts.jsonl")
    if r0:
        rows["round0_total_completions"] = sum(len(r["rewards"]) for r in r0)
    if rows:
        out["q3"] = rows


def curves(plt):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    any_ = False
    dpo = jsonl("runs/r1_dpo/metrics.jsonl")
    if dpo:
        any_ = True
        st = [m["step"] for m in dpo]
        for ax, k, t in zip(axes[0], ("loss", "margin", "accuracy"), ("DPO loss", "DPO implicit reward margin", "DPO preference accuracy")):
            ax.plot(st, [m[k] for m in dpo], color=C1)
            ax.set_title(t, color=INK, loc="left")
            ax.set_xlabel("optimizer step")
    for name, col, lab in (("r1_b2", C1, "B2"), ("r1_naive", C2, "naive B2")):
        pg = jsonl(f"runs/{name}/metrics.jsonl")
        if not pg:
            continue
        any_ = True
        st = [m["step"] for m in pg]
        for ax, k, t in zip(axes[1], ("clip_frac", "mean_w", "kl"), ("B2 clip fraction", "mean w_t", "KL to reference (k3)")):
            ax.plot(st, [m[k] for m in pg], color=col, label=lab)
            ax.set_title(t, color=INK, loc="left")
            ax.set_xlabel("optimizer step")
    if any_:
        axes[1][0].legend()
        fig.tight_layout()
        fig.savefig(PLOTS / "training_curves.png")
    plt.close(fig)


def rounds(out, plt):
    pts = []
    for rnd, p in ((0, "runs/round0/summary.json"), (1, "runs/round1/summary.json"), (2, "runs/round2/summary.json")):
        s = load(p)
        if s:
            pts.append((rnd, s["mean_reward"], s["zero_variance_frac"]))
    if not pts:
        return
    out["rounds"] = [{"round": r, "mean_train_reward": m, "zero_variance_frac": z} for r, m, z in pts]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, i, t, c in ((axes[0], 1, "mean train reward", C1), (axes[1], 2, "zero-variance fraction (k=0 or k=G)", C2)):
        ax.plot([p[0] for p in pts], [p[i] for p in pts], color=c, marker="o", ms=6)
        for p in pts:
            ax.annotate(f"{p[i]:.2f}", (p[0], p[i]), textcoords="offset points", xytext=(4, 4), fontsize=8, color=INK)
        ax.set_xticks([p[0] for p in pts])
        ax.set_xlabel("round")
        ax.set_title(t, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "rounds_reward_zero_variance.png")
    plt.close(fig)


def a2(out):
    """A2(b): reward with and without schema pruning on the same round-0 tasks/seed, and the KV memory saved."""
    full, pruned = load("runs/round0/summary.json"), load("runs/round0_pruned/summary.json")
    if not (full and pruned):
        return
    keys = ("mean_reward", "zero_variance_frac", "frac_k0")
    st = ("prompt_tokens_per_task", "prefill_tokens_per_task", "kv_mib_peak", "kv_cells_peak", "rollouts_per_hour",
          "decode_tok_per_s", "peak_rss_gb")
    out["a2"] = {n: {**{k: s[k] for k in keys}, **{k: s["sampler_stats"].get(k) for k in st}}
                 for n, s in (("full_schema", full), ("pruned", pruned))}
    f, p = out["a2"]["full_schema"], out["a2"]["pruned"]
    out["a2"]["kv_mib_saved"] = f["kv_mib_peak"] - p["kv_mib_peak"]
    out["a2"]["prompt_tokens_saved_frac"] = 1 - p["prompt_tokens_per_task"] / f["prompt_tokens_per_task"]


def bonus(out, plt):
    """Bonus: held-out pass@k against round (third round), KTO vs DPO on round 0, Llama-3.2-3B + QLoRA."""
    ev = {n: load(f"results/eval/{n}.json") for n in ("base", "dpo_r1", "b2_r1", "dpo_r2", "b2_r2", "dpo_r3", "b2_r3",
                                                      "kto_r1", "base_3b", "dpo_r1_3b", "b2_r1_3b")}
    pk = lambda n, k: ev[n][f"pass@{k}"] if ev.get(n) else None
    if ev["base"] and (ev["dpo_r3"] or ev["b2_r3"]):
        lines = {"DPO": ["base", "dpo_r1", "dpo_r2", "dpo_r3"], "B2": ["base", "b2_r1", "b2_r2", "b2_r3"]}
        out["passk_vs_round"] = {m: [{"round": r, "model": n, "pass@1": pk(n, 1), "pass@8": pk(n, 8)}
                                     for r, n in enumerate(ns) if ev.get(n)] for m, ns in lines.items()}
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
        for ax, k in zip(axes, (1, 8)):
            for (m, ns), c in zip(lines.items(), (C1, C2)):
                pts = [(r, pk(n, k)) for r, n in enumerate(ns) if ev.get(n)]
                ax.plot([x for x, _ in pts], [y for _, y in pts], color=c, marker="o", ms=6, label=m)
                ax.text(pts[-1][0] + 0.08, pts[-1][1], f"{pts[-1][1]:.3f}", color=c, fontsize=8, va="center")
            ax.set_xticks(range(4))
            ax.set_xlabel("round")
            ax.set_xlim(-0.2, 3.5)
            ax.set_title(f"held-out pass@{k}", color=INK, loc="left")
        axes[0].legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(PLOTS / "passk_vs_round.png")
        plt.close(fig)
    kto, dpo = load("runs/r1_kto/summary.json"), load("runs/r1_dpo/summary.json")
    if kto and ev["kto_r1"]:
        out["kto_vs_dpo"] = {
            "kto": {"completions_learned_from": kto["completions_learned_from"], "desirable": kto["desirable"],
                    "undesirable": kto["undesirable"], "pass@1": pk("kto_r1", 1), "pass@8": pk("kto_r1", 8),
                    "train_seconds": kto["seconds"]},
            "dpo": {"completions_learned_from": dpo["completions_learned_from"], "pairs": dpo["pairs"],
                    "pass@1": pk("dpo_r1", 1), "pass@8": pk("dpo_r1", 8), "train_seconds": dpo["seconds"]},
            "base": {"pass@1": pk("base", 1), "pass@8": pk("base", 8)}}
    r0 = load("runs/3b/round0/summary.json")
    if r0:
        out["llama3b_qlora"] = {"round0": {k: r0[k] for k in ("mean_reward", "zero_variance_frac")} | {
            k: r0["sampler_stats"][k] for k in ("rollouts_per_hour", "decode_tok_per_s", "peak_rss_gb", "kv_mib_peak")},
            "heldout": {n: {"pass@1": pk(n, 1), "pass@8": pk(n, 8)} for n in ("base_3b", "dpo_r1_3b", "b2_r1_3b")
                        if ev.get(n)},
            "train_seconds": {n: (load(f"runs/3b/{n}/summary.json") or {}).get("seconds") for n in ("r1_dpo", "r1_b2")}}


def throughput(out, plt):
    modes = load("results/partA/modes.json")
    if modes:
        out["partA"] = modes
        _modes_plot(modes, plt)
    _family_plot(plt)


def _modes_plot(modes, plt):
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    names = [m["config"] for m in modes]
    vals = [m["rollouts_per_hour"] for m in modes]
    bars = ax.barh(names, vals, color=C1, height=0.5)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,.0f}", va="center", color=INK, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("rollouts per hour (G = 8, 384 max new tokens, 32 cores)")
    ax.set_title("CPU sampler throughput", color=INK, loc="left")
    fig.savefig(PLOTS / "rollouts_per_hour.png")
    plt.close(fig)


def _family_plot(plt):
    fam = load("results/partA/family.json")
    if fam:
        fig, ax = plt.subplots(figsize=(5.2, 3))
        g = [x["G"] for x in fam["gain_vs_separate"]]
        ax.plot(g, [x["tg_tok_s"] for x in fam["gain_vs_separate"]], color=C1, marker="o", ms=6, label="G sequences in one batch")
        one = fam["gain_vs_separate"][0]["tg_tok_s"]
        ax.plot(g, [one] * len(g), color=C2, label="G separate runs (same total rate)")
        ax.axhline(fam["roofline"]["single_sequence_ceiling_tok_s"], color=INK2, ls="--", lw=1)
        ax.text(g[-1], fam["roofline"]["single_sequence_ceiling_tok_s"] * 1.06, "1-sequence roofline (136 GB/s / 0.8 GB)",
                fontsize=8, color=INK2, ha="right")
        ax.set_xscale("log", base=2)
        ax.set_xticks(g)
        ax.set_xticklabels([str(x) for x in g])
        ax.set_xlabel("parallel sequences G")
        ax.set_ylabel("decode tokens / s")
        ax.legend(loc="upper left")
        ax.set_title("Batched decode on a memory-bound CPU", color=INK, loc="left")
        fig.savefig(PLOTS / "family_batched_decode.png")
        plt.close(fig)


def main() -> None:
    PLOTS.mkdir(exist_ok=True)
    plt = style()
    out = {}
    for f in (lambda: q1(out, plt), lambda: q2(out, plt), lambda: q3(out), lambda: curves(plt),
              lambda: rounds(out, plt), lambda: a2(out), lambda: throughput(out, plt), lambda: bonus(out, plt)):
        f()
    (RES / "analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
