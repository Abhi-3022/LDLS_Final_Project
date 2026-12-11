"""The six required plots (project brief, "Required plots"), plus one for analysis Q5 (DPO reference, 3 seeds).

    python analysis/make_plots.py            -> results/plots/*.png

Reads only files already in the repository:
  1 rollouts per hour        results/part_a_table.csv
  2 log(pi_old/mu) histogram rollouts/prepass1_round0.summary.json
  3 training curves          runs/{dpo_r1,dpo_r2,dpo_r2_refbase,b2_r1,naive_r1,b2_r2,b2_r2_fresh}/metrics.csv
  4 reward / zero-variance   rollouts/round0_scored.jsonl, rollouts/round1_scored.jsonl, lab/data/tasks.jsonl
  5 ESS of stale data        results/ess.csv
  6 held-out pass@1/pass@8   results/heldout_table.csv
  7 Q5 seeds                 results/q5_seeds_table.csv
  8 bonus: pass@1 vs round   eval/heldout_{base,dpo_r1..r3,b2_r1..r3}_scored.jsonl (only once round 3 is evaluated)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "plots"
# categorical slots in fixed order (blue, orange, aqua, yellow, magenta, green), neutral gray for the reference
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY, INK, INK2 = "#9c9c9c", "#1f1f1f", "#5c5c5c"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.8,
})


def rcsv(p):
    with open(ROOT / p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=8)


# 1 ------------------------------------------------------------------------------------------------------------------
def plot_rollouts_per_hour():
    rows = {r["run"]: r for r in rcsv("results/part_a_table.csv")}
    names = [("naive", "Naive\n(G separate runs)"), ("a1", "A1\n(shared prefix)"), ("a1prune", "A1 + A2\n(+ pruning)")]
    vals = [float(rows[k]["rollouts_per_hour"]) for k, _ in names]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bars = ax.bar([n for _, n in names], vals, color=C[0], width=0.55)
    label_bars(ax, bars, lambda v: f"{v:,.0f}")
    ax.set_ylabel("rollouts per hour")
    ax.set_title("Sampler throughput, laptop CPU (6 P-cores, 46 tasks, G = 8)")
    ax.set_ylim(0, max(vals) * 1.18)
    save(fig, "1_rollouts_per_hour.png")


# 2 ------------------------------------------------------------------------------------------------------------------
def plot_log_ratio_hist():
    s = json.load(open(ROOT / "rollouts/prepass1_round0.summary.json", encoding="utf-8"))
    e, c = s["hist_edges"], s["hist_counts"]
    tot = s["tokens"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(e[:-1], [x / tot for x in c], width=[e[i + 1] - e[i] for i in range(len(c))], align="edge",
           color=C[0], edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    lc = math.log(s["C"])
    ax.axvline(lc, color=C[1], linestyle="--", linewidth=1.2)
    ax.text(lc + 0.05, ax.get_ylim()[1] * 0.4, f"log C = {lc:.2f}\n{100 * s['frac_truncated_at_C']:.1f}% of tokens\ntruncated",
            color=INK, fontsize=8, va="top")
    ax.set_xlabel("per-token log(pi_old / mu)   (pi_old = NF4 base on GPU, mu = Q4_K_M on CPU)\n"
                  "values beyond +/-3 are counted in the end bins")
    ax.set_ylabel("fraction of tokens (log scale)")
    ax.set_title(f"Round 0: quantization gap, {tot:,} tokens, mean |log ratio| = {s['mean_abs']:.3f}")
    save(fig, "2_log_ratio_hist.png")


# 3 ------------------------------------------------------------------------------------------------------------------
def metrics(run):
    p = ROOT / "runs" / run / "metrics.csv"
    return rcsv(p.relative_to(ROOT)) if p.exists() else None


def plot_training_curves():
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6))
    dpo = [("dpo_r1", "DPO round 1", C[0], "-"), ("dpo_r2", "DPO round 2 (ref = init)", C[1], "-"),
           ("dpo_r2_refbase", "DPO round 2 (ref = base)", C[2], "-")]
    for (col, title, ylab) in [("loss", "DPO loss", "loss"), ("margin", "DPO reward margin", "margin"),
                               ("accuracy", "DPO pair accuracy", "accuracy")]:
        ax = axs[0, ["loss", "margin", "accuracy"].index(col)]
        for run, lab, color, ls in dpo:
            m = metrics(run)
            if m:
                ax.plot([int(r["step"]) for r in m], [float(r[col]) for r in m], color=color, ls=ls, label=lab)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.set_ylabel(ylab)
    axs[0, 0].axhline(math.log(2), color=GRAY, lw=0.8, ls=":")
    axs[0, 0].legend(fontsize=7)
    pg = [("b2_r1", "B2 round 1", C[0], "-"), ("naive_r1", "Naive round 1 (w = 1, pi_old = mu)", C[1], "-"),
          ("b2_r2", "B2 round 2 (fresh + stale)", C[2], "-"), ("b2_r2_fresh", "B2 round 2 (fresh only)", C[3], "-")]
    for i, (col, title, ylab) in enumerate([("clip_frac", "Clip fraction", "fraction of tokens clipped"),
                                             ("mean_w", "Mean truncated weight w_t", "mean w"),
                                             ("kl", "KL to reference (k3)", "KL (log scale)")]):
        ax = axs[1, i]
        for run, lab, color, ls in pg:
            m = metrics(run)
            if m:
                ax.plot([int(r["step"]) for r in m], [float(r[col]) for r in m], color=color, ls=ls, label=lab,
                        linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.set_ylabel(ylab)
        if col == "kl":
            ax.set_yscale("log")
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.suptitle("Training curves (RTX 5090, Bhaskera stack, NF4 + LoRA r = 16)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    save(fig, "3_training_curves.png")


# 4 ------------------------------------------------------------------------------------------------------------------
def plot_reward_per_round():
    tier = {}
    for line in open(ROOT / "lab/data/tasks.jsonl", encoding="utf-8"):
        t = json.loads(line)
        tier[t["task_id"]] = t["tier"]
    rounds = [("Round 0\n(mu = base)", "rollouts/round0_scored.jsonl"),
              ("Round 1\n(mu = base + DPO-r1)", "rollouts/round1_scored.jsonl")]
    mean_r, zero, tiers = [], [], []
    for _, p in rounds:
        rs = [json.loads(l) for l in open(ROOT / p, encoding="utf-8")]
        allr = [x for r in rs for x in r["rewards"]]
        mean_r.append(sum(allr) / len(allr))
        zero.append(sum(1 for r in rs if len(set(r["rewards"])) == 1) / len(rs))
        tiers.append([sum(x for r in rs if tier[r["task_id"]] == k for x in r["rewards"]) /
                      max(1, sum(len(r["rewards"]) for r in rs if tier[r["task_id"]] == k)) for k in (1, 2, 3, 4)])
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.1))
    x = range(len(rounds))
    b = axs[0].bar(x, mean_r, color=C[0], width=0.32, label="mean train reward")
    label_bars(axs[0], b, lambda v: f"{v:.3f}")
    b = axs[0].bar([i + 0.34 for i in x], zero, color=C[1], width=0.32, label="zero-variance fraction (k = 0 or G)")
    label_bars(axs[0], b, lambda v: f"{v:.2f}")
    axs[0].set_xticks([i + 0.17 for i in x], [n for n, _ in rounds])
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=7, loc="upper left")
    axs[0].set_title("Train rollouts (212 tasks x 8)")
    w = 0.38
    for j, (lab, _) in enumerate(rounds):
        b = axs[1].bar([k + (j - 0.5) * w for k in range(4)], tiers[j], width=w, color=C[j],
                       label=lab.replace("\n", " "))
        label_bars(axs[1], b, lambda v: f"{v:.2f}")
    axs[1].set_xticks(range(4), ["tier 1", "tier 2", "tier 3", "tier 4"])
    axs[1].set_ylim(0, 1)
    axs[1].set_ylabel("mean reward")
    axs[1].set_title("Mean train reward by tier")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "4_reward_per_round.png")


# 5 ------------------------------------------------------------------------------------------------------------------
def plot_ess():
    rows = [r for r in rcsv("results/ess.csv") if r["subset"] == "all"]
    short = ["round-0 data\npi_old = base\n(round 1)", "round-0 data (stale)\npi_old = B2-r1\n(round 2)",
             "round-1 data (fresh,\nmu = DPO-r1)\npi_old = B2-r1"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = range(len(rows))
    seq = [float(r["seq_ESS_frac"]) for r in rows]
    tok = [float(r["token_trunc_ESS_frac"]) for r in rows]
    b1 = ax.bar([i - 0.18 for i in x], seq, width=0.34, color=C[1], label="sequence-level weights W_i = prod_t pi_old/mu")
    b2 = ax.bar([i + 0.18 for i in x], tok, width=0.34, color=C[0], label="per-token truncated w_t = min(pi_old/mu, C)")
    label_bars(ax, b1, lambda v: f"{100 * v:.2f}%")
    label_bars(ax, b2, lambda v: f"{100 * v:.0f}%")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 2)
    ax.set_xticks(list(x), short[:len(rows)], fontsize=7.5)
    ax.set_ylabel("ESS / N (log scale)")
    ax.set_title("Effective sample size of rollout data under the training policy (N = 1,696)")
    ax.legend(fontsize=7, loc="center right")
    save(fig, "5_ess.png")


# 6 ------------------------------------------------------------------------------------------------------------------
def plot_heldout():
    rows = rcsv("results/heldout_table.csv")
    fig, (ax, axt) = plt.subplots(2, 1, figsize=(8.2, 6.0), gridspec_kw={"height_ratios": [1.1, 1]})
    x = range(len(rows))
    p1 = [float(r["pass@1_all"]) for r in rows]
    p8 = [float(r["pass@8_all"]) for r in rows]
    b = ax.bar([i - 0.2 for i in x], p1, width=0.38, color=C[0], label="pass@1")
    label_bars(ax, b, lambda v: f"{v:.2f}")
    b = ax.bar([i + 0.2 for i in x], p8, width=0.38, color=C[1], label="pass@8")
    label_bars(ax, b, lambda v: f"{v:.2f}")
    ax.set_xticks(list(x), [r["model"] for r in rows], fontsize=7.5)
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Held-out evaluation: 40 tasks from 4 unseen templates, 16 samples each (unbiased pass@k)")
    axt.axis("off")
    cols = ["model", "pass@1", "pass@8", "pass@1 tier 1", "tier 2", "tier 3", "tier 4", "mean tokens"]
    cell = [[r["model"], f"{float(r['pass@1_all']):.3f}", f"{float(r['pass@8_all']):.3f}",
             f"{float(r['pass@1_tier1']):.2f}", f"{float(r['pass@1_tier2']):.2f}", f"{float(r['pass@1_tier3']):.2f}",
             f"{float(r['pass@1_tier4']):.2f}", r["mean_completion_tokens"]] for r in rows]
    t = axt.table(cellText=cell, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#dddddd")
        if i == 0:
            c.set_text_props(weight="bold", color=INK)
            c.set_facecolor("#f4f4f4")
    fig.tight_layout()
    save(fig, "6_heldout_passk.png")


# 7 (Q5) ------------------------------------------------------------------------------------------------------------
def plot_q5():
    p = ROOT / "results/q5_seeds_table.csv"
    if not p.exists():
        return
    rows = {r["model"]: float(r["pass@1_all"]) for r in rcsv("results/q5_seeds_table.csv")}
    groups = [("ref = init\n(round-1 policy)", [rows.get(f"dpo_r2_s{s}") for s in (0, 1, 2)], C[1]),
              ("ref = base", [rows.get(f"refbase_s{s}") for s in (0, 1, 2)], C[2])]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for i, (lab, vals, color) in enumerate(groups):
        vals = [v for v in vals if v is not None]
        ax.scatter([i + d for d, _ in zip((-0.06, 0.0, 0.06), vals)], vals, s=60, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        m = sum(vals) / len(vals)
        ax.hlines(m, i - 0.18, i + 0.18, color=INK, linewidth=1.5)
        ax.annotate(f"mean {m:.3f}\nrange {min(vals):.2f}-{max(vals):.2f}", (i + 0.22, m), va="center", fontsize=7.5,
                    color=INK)
    if "dpo_r1" in rows:
        ax.axhline(rows["dpo_r1"], color=GRAY, ls="--", lw=1)
        ax.text(1.45, rows["dpo_r1"] + 0.008, f"DPO-r1 (start) {rows['dpo_r1']:.3f}", fontsize=7.5, color=INK2,
                ha="right")
    ax.set_xticks([0, 1], [g[0] for g in groups])
    ax.set_xlim(-0.5, 1.6)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("held-out pass@1")
    ax.set_title("Q5: DPO round-2 reference, 3 seeds each (same 81 pairs)")
    save(fig, "7_q5_dpo_reference_seeds.png")


# 8 (bonus) ---------------------------------------------------------------------------------------------------------
def heldout_pass1(name):
    """Unbiased pass@1 = per-task share of correct samples, averaged over tasks; also the task-level standard error."""
    p = ROOT / "eval" / f"heldout_{name}_scored.jsonl"
    if not p.exists():
        return None
    per = [sum(r["rewards"]) / len(r["rewards"]) for r in map(json.loads, open(p, encoding="utf-8"))]
    m = sum(per) / len(per)
    se = (sum((x - m) ** 2 for x in per) / (len(per) - 1)) ** 0.5 / len(per) ** 0.5
    return m, se


def plot_pass1_vs_round():
    if heldout_pass1("dpo_r3") is None and heldout_pass1("b2_r3") is None:
        return
    base = heldout_pass1("base")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for k, (fam, lab) in enumerate([("dpo", "DPO (ref = previous round)"), ("b2", "B2 (fresh + stale data)")]):
        pts = [(0, base)] + [(r, heldout_pass1(f"{fam}_r{r}")) for r in (1, 2, 3)]
        pts = [(r, v) for r, v in pts if v is not None]
        xs = [r + (k - 0.5) * 0.06 for r, _ in pts]
        ax.errorbar(xs, [v[0] for _, v in pts], yerr=[v[1] for _, v in pts], color=C[k], marker="o", ms=6,
                    capsize=3, lw=1.8, label=lab)
    ax.set_xticks([0, 1, 2, 3], ["0\n(base)", "1", "2", "3"])
    ax.set_xlabel("training round")
    ax.set_ylabel("held-out pass@1")
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Held-out pass@1 by round (40 tasks x 16; bars = 1 s.e. over tasks)")
    save(fig, "8_bonus_pass1_vs_round.png")


# report figure: histogram (Q1) and pass@1-by-round (bonus) side by side, to save page space -----------------------
def plot_report_combo():
    a, b = OUT / "2_log_ratio_hist.png", OUT / "8_bonus_pass1_vs_round.png"
    if not (a.exists() and b.exists()):
        return
    ia, ib = plt.imread(a), plt.imread(b)
    wa, wb = ia.shape[1] / ia.shape[0], ib.shape[1] / ib.shape[0]
    fig, axs = plt.subplots(1, 2, figsize=(11, 11 / (wa + wb) * 1.02), gridspec_kw={"width_ratios": [wa, wb]})
    for ax, im, tag in zip(axs, (ia, ib), ("(a)", "(b)")):
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(tag, loc="left", fontsize=11)
    fig.subplots_adjust(left=0, right=1, top=0.94, bottom=0, wspace=0.02)
    save(fig, "report_fig_hist_and_rounds.png")


# shared data for the analysis plots ------------------------------------------------------------------------------
def _signal_completions(rollouts):
    """completions in groups with reward variance (what B2 learns from)"""
    p = ROOT / rollouts
    if not p.exists():
        return None
    rs = [json.loads(l) for l in open(p, encoding="utf-8")]
    return sum(len(r["rewards"]) for r in rs if len(set(r["rewards"])) > 1)


def _pair_completions(pairs):
    p = ROOT / pairs
    return 2 * sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else None


def q3_points():
    """(label, completions learned from, held-out pass@1 change over the policy the round started from)"""
    p1 = {n: (heldout_pass1(n) or (None,))[0] for n in
          ["base", "dpo_r1", "b2_r1", "dpo_r2", "b2_r2", "b2_r2_fresh", "dpo_r3", "b2_r3"]}
    s0, s1, s2 = (_signal_completions(f"rollouts/round{k}_scored.jsonl") for k in (0, 1, 2))
    d0, d1, d2 = (_pair_completions(f"rollouts/pairs_round{k}.jsonl") for k in (0, 1, 2))
    pts = [("DPO r1", d0, "dpo_r1", "base"), ("B2 r1", s0, "b2_r1", "base"),
           ("DPO r2", d1, "dpo_r2", "dpo_r1"), ("B2 r2", (s1 or 0) + (s0 or 0), "b2_r2", "b2_r1"),
           ("B2 r2 fresh", s1, "b2_r2_fresh", "b2_r1"),
           ("DPO r3", d2, "dpo_r3", "dpo_r2"), ("B2 r3", (s2 or 0) + (s1 or 0), "b2_r3", "b2_r2")]
    out = []
    for lab, n, m, start in pts:
        if n and p1.get(m) is not None and p1.get(start) is not None:
            out.append((lab, n, p1[m] - p1[start]))
    return out


def q4_bandwidth():
    """implied weight traffic: one sequence reads all weights per token; G sequences in a batch share one read"""
    size = (ROOT / "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    gb = size.stat().st_size / 1e9 if size.exists() else 0.808
    nv = json.load(open(ROOT / "results/a2_naive.json"))["decode_tokens_per_s"]
    a1 = json.load(open(ROOT / "results/a2_a1.json"))
    return gb, [("1 sequence\n(naive)", nv, nv * gb), (f"{a1['G']} sequences\n(A1 batch)", a1["decode_tokens_per_s"],
                                                       a1["decode_tokens_per_s"] / a1["G"] * gb)]


STREAM_GBS = 52.1   # laptop STREAM bandwidth (Project 1)


def plot_q3():
    pts = q3_points()
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    _draw_q3(ax, pts, fs=8)
    ax.set_title("Q3: completions learned from vs held-out gain per round")
    save(fig, "9_q3_data_use.png")


def _draw_q3(ax, pts, fs=8):
    for lab, n, g in pts:
        col = C[0] if lab.startswith("DPO") else C[1]
        ax.scatter(n, g, s=55, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        off = {"B2 r3": (-34, 7), "B2 r2": (4, -11), "DPO r3": (6, -3)}.get(lab, (5, 4))
        ax.annotate(lab, (n, g), xytext=off, textcoords="offset points", fontsize=fs, color=INK)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("completions learned from")
    ax.set_ylabel("held-out pass@1 change")


def plot_q4():
    gb, rows = q4_bandwidth()
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    _draw_q4(ax, gb, rows)
    save(fig, "10_q4_batched_decode.png")


def _draw_q4(ax, gb, rows, fs=8):
    b = ax.bar([r[0] for r in rows], [r[2] for r in rows], color=C[0], width=0.5)
    for bar, r in zip(b, rows):
        ax.annotate(f"{r[2]:.0f} GB/s\n({r[1]:.0f} tok/s)", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=fs, color=INK)
    ax.axhline(STREAM_GBS, color=C[1], ls="--", lw=1.2)
    ax.text(1.45, STREAM_GBS + 1.5, f"STREAM {STREAM_GBS:.0f} GB/s", ha="right", fontsize=fs, color=INK)
    ax.set_ylim(0, 62)
    ax.set_ylabel("weight traffic (GB/s)")
    ax.set_title(f"Q4: decode weight traffic ({gb * 1000:.0f} MB model)")


def round_stats():
    tier = {json.loads(l)["task_id"]: json.loads(l)["tier"] for l in open(ROOT / "lab/data/tasks.jsonl", encoding="utf-8")}
    out = []
    for k in (0, 1, 2):
        p = ROOT / f"rollouts/round{k}_scored.jsonl"
        if not p.exists():
            continue
        rs = [json.loads(l) for l in open(p, encoding="utf-8")]
        allr = [x for r in rs for x in r["rewards"]]
        out.append((k, sum(allr) / len(allr), sum(1 for r in rs if len(set(r["rewards"])) == 1) / len(rs)))
    return out


def plot_report_panels():
    """One 2 x 4 figure for the 4-page report: a plot for Part A and every analysis question."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6))
    # (a) rollouts per hour
    rows = {r["run"]: r for r in rcsv("results/part_a_table.csv")}
    vals = [float(rows[k]["rollouts_per_hour"]) for k in ("naive", "a1", "a1prune")]
    b = axs[0, 0].bar(["Naive", "A1", "A1 + A2"], vals, color=C[0], width=0.55)
    label_bars(axs[0, 0], b, lambda v: f"{v:,.0f}")
    axs[0, 0].set_ylim(0, 3200)
    axs[0, 0].set_title("(a) Part A: rollouts per hour")
    # (b) histogram
    sm = json.load(open(ROOT / "rollouts/prepass1_round0.summary.json", encoding="utf-8"))
    e, c, tot = sm["hist_edges"], sm["hist_counts"], sm["tokens"]
    axs[0, 1].bar(e[:-1], [x / tot for x in c], width=[e[i + 1] - e[i] for i in range(len(c))], align="edge", color=C[0])
    axs[0, 1].set_yscale("log")
    axs[0, 1].axvline(math.log(sm["C"]), color=C[1], ls="--", lw=1)
    axs[0, 1].set_xlabel("per-token log(pi_old / mu)")
    axs[0, 1].set_title(f"(b) Q1: {100 * sm['frac_truncated_at_C']:.1f}% of tokens truncated at C")
    # (c) reward and zero-variance per round
    rs = round_stats()
    x = [r[0] for r in rs]
    axs[0, 2].bar([i - 0.18 for i in x], [r[1] for r in rs], width=0.34, color=C[0], label="mean train reward")
    axs[0, 2].bar([i + 0.18 for i in x], [r[2] for r in rs], width=0.34, color=C[1], label="zero-variance fraction")
    for i, r in zip(x, rs):
        axs[0, 2].text(i - 0.18, r[1] + 0.01, f"{r[1]:.2f}", ha="center", va="bottom", fontsize=7)
        axs[0, 2].text(i + 0.18, r[2] + 0.01, f"{r[2]:.2f}", ha="center", va="bottom", fontsize=7)
    axs[0, 2].set_xticks(x, [f"round {i}" for i in x])
    axs[0, 2].set_ylim(0, 0.8)
    axs[0, 2].legend(fontsize=7, loc="upper left")
    axs[0, 2].set_title("(c) train reward and silent groups per round")
    # (d) ESS
    er = [r for r in rcsv("results/ess.csv") if r["subset"] == "all"]
    lab = ["r0 -> base", "r0 stale\n-> B2-r1", "r1 fresh\n-> B2-r1"][:len(er)]
    xx = range(len(er))
    b1 = axs[0, 3].bar([i - 0.18 for i in xx], [float(r["seq_ESS_frac"]) for r in er], width=0.34, color=C[1], label="sequence weights")
    b2 = axs[0, 3].bar([i + 0.18 for i in xx], [float(r["token_trunc_ESS_frac"]) for r in er], width=0.34, color=C[0], label="per-token truncated")
    label_bars(axs[0, 3], b1, lambda v: f"{100 * v:.2f}%")
    label_bars(axs[0, 3], b2, lambda v: f"{v:.2f}")
    axs[0, 3].set_yscale("log")
    axs[0, 3].set_ylim(5e-4, 60)
    axs[0, 3].set_xticks(list(xx), lab, fontsize=7)
    axs[0, 3].legend(fontsize=7, loc="upper left", ncol=2)
    axs[0, 3].set_title("(d) Q2: ESS / N (log scale)")
    # (e) Q3
    _draw_q3(axs[1, 0], q3_points(), fs=7)
    axs[1, 0].set_title("(e) Q3: data used vs held-out gain")
    # (f) Q4
    gb, rows4 = q4_bandwidth()
    _draw_q4(axs[1, 1], gb, rows4, fs=7)
    axs[1, 1].set_title("(f) Q4: decode weight traffic")
    # (g) Q5 seeds
    q5 = {r["model"]: float(r["pass@1_all"]) for r in rcsv("results/q5_seeds_table.csv")}
    for i, (nm, keys, col) in enumerate([("ref = init", [f"dpo_r2_s{s}" for s in (0, 1, 2)], C[1]),
                                         ("ref = base", [f"refbase_s{s}" for s in (0, 1, 2)], C[2])]):
        v = [q5[k] for k in keys if k in q5]
        axs[1, 2].scatter([i + d for d in (-0.06, 0, 0.06)][:len(v)], v, s=40, color=col, edgecolor="white", zorder=3)
        axs[1, 2].hlines(sum(v) / len(v), i - 0.2, i + 0.2, color=INK, lw=1.3)
    if "dpo_r1" in q5:
        axs[1, 2].axhline(q5["dpo_r1"], color=GRAY, ls="--", lw=1)
        axs[1, 2].text(1.4, q5["dpo_r1"] + 0.01, "DPO-r1 start", ha="right", fontsize=7, color=INK2)
    axs[1, 2].set_xticks([0, 1], ["ref = init", "ref = base"])
    axs[1, 2].set_xlim(-0.5, 1.5)
    axs[1, 2].set_ylim(0, 0.5)
    axs[1, 2].set_ylabel("held-out pass@1")
    axs[1, 2].set_title("(g) Q5: round-2 DPO, 3 seeds each")
    # (h) bonus
    base = heldout_pass1("base")
    for k, (fam, lab2) in enumerate([("dpo", "DPO"), ("b2", "B2")]):
        pts = [(0, base)] + [(r, heldout_pass1(f"{fam}_r{r}")) for r in (1, 2, 3)]
        pts = [(r, v) for r, v in pts if v is not None]
        axs[1, 3].errorbar([r + (k - 0.5) * 0.06 for r, _ in pts], [v[0] for _, v in pts], yerr=[v[1] for _, v in pts],
                           color=C[k], marker="o", ms=4, capsize=2, lw=1.5, label=lab2)
    axs[1, 3].set_xticks([0, 1, 2, 3])
    axs[1, 3].set_xlabel("round")
    axs[1, 3].set_ylim(0, 0.6)
    axs[1, 3].legend(fontsize=7)
    axs[1, 3].set_title("(h) Bonus: held-out pass@1 by round")
    fig.tight_layout(w_pad=1.2, h_pad=1.5)
    save(fig, "report_panels.png")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})


def plot_reward_per_round_all():
    rs = round_stats()
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    x = [r[0] for r in rs]
    b = ax.bar([i - 0.18 for i in x], [r[1] for r in rs], width=0.34, color=C[0], label="mean train reward")
    label_bars(ax, b, lambda v: f"{v:.2f}")
    b = ax.bar([i + 0.18 for i in x], [r[2] for r in rs], width=0.34, color=C[1], label="zero-variance fraction")
    label_bars(ax, b, lambda v: f"{v:.2f}")
    ax.set_xticks(x, [f"round {i}" for i in x])
    ax.set_ylim(0, 0.8)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Train reward and zero-variance groups per round (212 tasks x 8)")
    save(fig, "4b_reward_per_round_all.png")


if __name__ == "__main__":
    plot_rollouts_per_hour()
    plot_log_ratio_hist()
    plot_training_curves()
    plot_reward_per_round()
    plot_ess()
    plot_heldout()
    plot_q5()
    plot_pass1_vs_round()
    plot_report_combo()
    plot_q3()
    plot_q4()
    plot_reward_per_round_all()
    plot_report_panels()
