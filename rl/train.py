"""GPU stage of the loop: prepass (teacher-forced log-probs), DPO, and off-policy clipped PG (B2 / naive B2).

Built on the Bhaskera stack: the YAML is a Bhaskera config (model / lora / training sections, parsed
by bhaskera.config) plus an `rl:` section that Bhaskera ignores.  Bhaskera loads the model, finds the
LoRA targets structurally (attention + MLP projections for Llama), applies LoRA / QLoRA, and builds
the AdamW optimizer and the warm-up + cosine schedule; it also exports the merged HF checkpoint.
Bhaskera's own trainer only implements the SFT / CPT cross-entropy, so the loop below is ours and
calls rl.losses.

    python -m rl.train --config configs/r1_prepass.yaml          # pi_old / pi_ref log-probs
    python -m rl.train --config configs/r1_b2.yaml               # B2      (configs/r1_naive.yaml: naive B2)
    python -m rl.train --config configs/r1_dpo.yaml              # DPO
    python -m rl.train --config configs/r1_kto.yaml              # bonus: KTO on unpaired verifier labels
    add --dry-run for the CPU smoke test (2 optimizer steps / 2 groups, tiny model config)
    round 3 (bonus): python -m rl.train --config configs/r3_dpo.yaml --env R2_BEST=r2_dpo
    every real GPU run appends its row to gpu_budget.csv (use --purpose "..." for the text)

The GPU never samples: every log-prob comes from a teacher-forced forward pass over stored rollouts.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import data as D  # noqa: E402
from rl.logprobs import completion_logprobs, sequence_sums  # noqa: E402
from rl.losses import dpo_loss, group_advantages, kto_loss, pg_loss  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# config and model
# ------------------------------------------------------------------------------------------------


def load_cfg(path: str):
    from bhaskera.config import load_config
    raw = yaml.safe_load(Path(path).read_text())
    cfg = load_config(path)                       # Bhaskera sections (unknown `rl:` key is ignored)
    rl = raw.get("rl", {})
    return cfg, rl


def resolve(p) -> Path:
    p = Path(os.path.expandvars(str(p)))
    return p if p.is_absolute() else ROOT / p


def build_policy(cfg, rl: dict, device: torch.device):
    """Bhaskera model + LoRA; optionally continue from a saved adapter (round 2)."""
    from bhaskera.models import build_model
    cfg.model.fused_linear_ce = False             # we compute log-probs ourselves (rl/logprobs.py)
    cfg.lora.enabled = True
    if float(cfg.lora.dropout) != 0.0:
        log(f"lora.dropout={cfg.lora.dropout} -> 0.0 (dropout would make rho != 1 at the first step)")
        cfg.lora.dropout = 0.0
    model, profile = build_model(cfg, device)
    init = rl.get("init_adapter")
    if init:
        load_adapter(model, resolve(init))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    targets = sorted({n.split(".lora_A")[0].split(".")[-1] for n, _ in model.named_parameters() if ".lora_A" in n})
    log(f"model {cfg.model.name} | dtype {profile.model_dtype} | quantization {cfg.model.quantization} | "
        f"LoRA r={cfg.lora.r} alpha={cfg.lora.alpha} targets={targets} | trainable {n_train:,} / {n_all:,}")
    return model, profile


def load_adapter(model, adapter_dir: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
    if missing:
        raise RuntimeError(f"adapter {adapter_dir} did not cover {len(missing)} LoRA tensors, e.g. {missing[:2]}")
    log(f"loaded adapter {adapter_dir} ({len(sd)} tensors)")


def autocast_ctx(device: torch.device, cfg):
    if device.type == "cuda" and str(cfg.model.dtype) in ("bfloat16", "auto"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seq_logprobs(model, device, cfg, prompts, completions, pad_id, grad: bool, entropy: bool = False):
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    with ctx, autocast_ctx(device, cfg):
        return completion_logprobs(model, prompts, completions, pad_id=pad_id, return_entropy=entropy)


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def save_outputs(model, cfg, out_dir: Path, export_merged: bool) -> None:
    ad = out_dir / "adapter"
    model.save_pretrained(str(ad))                      # PEFT adapter -> convert_lora_to_gguf.py
    log(f"saved adapter -> {ad}")
    if export_merged and str(cfg.model.quantization) == "qlora":
        log("QLoRA: skipping the merged HF export (4-bit base); the PEFT adapter is the artefact")
        export_merged = False
    if export_merged:
        from bhaskera.serving.export import export_hf  # merged HF checkpoint (C5 reference, merge path)
        export_hf(model, str(out_dir / "hf_merged"), source=cfg.model.name, dtype=torch.bfloat16)
        log(f"exported merged HF model -> {out_dir / 'hf_merged'}")


class Metrics:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w")

    def write(self, row: dict) -> None:
        row = {k: (float(v) if torch.is_tensor(v) else v) for k, v in row.items()}
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


# ------------------------------------------------------------------------------------------------
# prepass: teacher-forced log-probs of every stored completion
# ------------------------------------------------------------------------------------------------


def run_prepass(cfg, rl, device, args) -> None:
    """For every completion: log pi_old and log pi_ref per token (fp32, bf16 forward, as in training).

    pi_ref = base model (adapter disabled).  pi_old = the policy at the start of the next round:
    the base model in round 1 (then old == ref and is computed once), the round-1 adapter in round 2.
    Micro-batch = one task's G completions, exactly as the trainer will see them, so rho = 1 at the
    first step up to kernel non-determinism.
    """
    model, _ = build_policy(cfg, rl, device)
    model.eval()
    pad = int(rl.get("pad_id", 0))
    groups = D.load_groups([{"path": resolve(s["path"]), "tag": s["tag"]} for s in rl["rollouts"]])
    if args.dry_run:
        groups = groups[:2]
    has_old = bool(rl.get("init_adapter"))
    out = {}
    t = time.time()
    for i, g in enumerate(groups):
        P = [g.prompt_ids] * len(g.token_ids)
        if has_old:
            lp_old, L = seq_logprobs(model, device, cfg, P, g.token_ids, pad, grad=False)
            with model.disable_adapter():
                lp_ref, _ = seq_logprobs(model, device, cfg, P, g.token_ids, pad, grad=False)
        else:   # LoRA B = 0 at init: the policy IS the base model; compute through the same (adapter-on) path
            lp_old, L = seq_logprobs(model, device, cfg, P, g.token_ids, pad, grad=False)
            lp_ref = lp_old
        old_s = torch.split(lp_old.float().cpu(), L.tolist())
        ref_s = torch.split(lp_ref.float().cpu(), L.tolist())
        for k, o, r in zip(g.keys, old_s, ref_s):
            out[k] = {"old": o.clone(), "ref": r.clone()}
        if (i + 1) % 20 == 0 or i + 1 == len(groups):
            log(f"prepass {i + 1}/{len(groups)} groups ({(time.time() - t) / (i + 1):.2f}s/group)")
        if time.time() - T0 > 60 * float(rl.get("time_limit_min", 34)):
            raise SystemExit("prepass hit the time limit before finishing (no partial file written)")
    dst = resolve(rl["out"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"logprobs": out, "meta": {"config": args.config, "old_is_adapter": has_old,
                                         "init_adapter": rl.get("init_adapter"), "model": cfg.model.name,
                                         "dtype": str(cfg.model.dtype), "quantization": cfg.model.quantization,
                                         "n_completions": len(out), "seconds": time.time() - T0}}, dst)
    log(f"wrote {len(out)} completions -> {dst}")


# ------------------------------------------------------------------------------------------------
# B2 / naive B2
# ------------------------------------------------------------------------------------------------


def run_pg(cfg, rl, device, args) -> None:
    from bhaskera.trainer.optim import build_optimizer, build_scheduler
    naive = bool(rl.get("naive", False))
    out_dir = resolve(rl["out_dir"])
    groups = D.load_groups([{"path": resolve(s["path"]), "tag": s["tag"]} for s in rl["rollouts"]])
    n_all = len(groups)
    zero_var = sum(g.zero_variance for g in groups)
    if not rl.get("keep_zero_variance", False):
        groups = [g for g in groups if not g.zero_variance]          # A = 0: no gradient, only cost
    lp = torch.load(resolve(rl["logprobs"]))["logprobs"] if rl.get("logprobs") else {}
    if not naive:
        missing = [k for g in groups for k in g.keys if k not in lp]
        if missing:
            raise SystemExit(f"{len(missing)} completions have no prepass log-probs, e.g. {missing[:3]}")
    std_norm = bool(rl.get("std_normalize", True))
    for g in groups:
        g.adv = group_advantages(torch.tensor(g.rewards), std_normalize=std_norm)
    tps = int(rl.get("tasks_per_step", 8))
    epochs = int(rl.get("epochs", 2))
    steps_per_epoch = math.ceil(len(groups) / tps)
    cfg.training.max_steps = epochs * steps_per_epoch if not args.dry_run else 2
    log(f"B2{' (naive: w=1, pi_old=mu)' if naive else ''}: {n_all} groups, {zero_var} zero-variance "
        f"({'dropped' if not rl.get('keep_zero_variance') else 'kept'}) -> {len(groups)} groups, "
        f"{sum(len(g.token_ids) for g in groups)} completions; {epochs} passes x {steps_per_epoch} steps of {tps} tasks")

    model, _ = build_policy(cfg, rl, device)
    model.train()
    opt = build_optimizer(model, cfg.training)
    sched = build_scheduler(opt, cfg.training)
    pad = int(rl.get("pad_id", 0))
    kw = dict(clip_eps=float(rl.get("clip_eps", 0.2)), trunc_c=float(rl.get("trunc_c", 2.0)),
              kl_beta=float(rl.get("kl_beta", 0.02)), naive=naive)
    met = Metrics(out_dir / "metrics.jsonl")
    step = 0
    stop = False
    for epoch in range(epochs):
        for sg in D.batches(groups, tps, seed=int(cfg.training.seed), epoch=epoch):
            if args.dry_run and step >= 2:
                stop = True
                break
            n_tok = sum(len(t) for g in sg for t in g.token_ids)
            agg = {}
            ts = time.time()
            for g in sg:
                G = len(g.token_ids)
                logp, L, ent = seq_logprobs(model, device, cfg, [g.prompt_ids] * G, g.token_ids, pad, grad=True,
                                            entropy=True)
                mu = torch.tensor([x for row in g.mu_lp for x in row], device=device, dtype=torch.float32)
                if naive:
                    old = mu
                    ref = (torch.cat([lp[k]["ref"] for k in g.keys]).to(device) if lp else None)
                else:
                    old = torch.cat([lp[k]["old"] for k in g.keys]).to(device)
                    ref = torch.cat([lp[k]["ref"] for k in g.keys]).to(device)
                adv = torch.repeat_interleave(g.adv.to(device), L)
                loss, st = pg_loss(logp.float(), old, mu, ref, adv, n_tok, **kw)
                loss.backward()
                st["entropy_sum"] = ent.sum()
                st["log_old_mu_abs_sum"] = (old - mu).abs().sum()
                for k, v in st.items():
                    agg[k] = agg.get(k, 0.0) + (float(v) if k != "abs_log_rho_max" else 0.0)
                agg["abs_log_rho_max"] = max(agg.get("abs_log_rho_max", 0.0), float(st["abs_log_rho_max"]))
            gn = torch.nn.utils.clip_grad_norm_(trainable(model), float(cfg.training.grad_clip or cfg.training.max_grad_norm))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            met.write({"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], "loss": agg["pg_loss"] + kw["kl_beta"] * agg["kl"],
                       "pg_loss": agg["pg_loss"], "kl": agg["kl_tok_sum"] / n_tok,
                       "clip_frac": agg["clip_count"] / n_tok, "rho_out_frac": agg["rho_out_count"] / n_tok,
                       "mean_w": agg["w_sum"] / n_tok, "trunc_frac": agg["trunc_count"] / n_tok,
                       "mean_rho": agg["rho_sum"] / n_tok, "max_abs_log_rho": agg["abs_log_rho_max"],
                       "mean_abs_log_old_mu": agg["log_old_mu_abs_sum"] / n_tok, "entropy": agg["entropy_sum"] / n_tok,
                       "grad_norm": float(gn), "reward_mean": sum(sum(g.rewards) for g in sg) / sum(len(g.rewards) for g in sg),
                       "tokens": n_tok, "sec": time.time() - ts})
            if time.time() - T0 > 60 * float(rl.get("time_limit_min", 34)):
                log("time limit reached: stopping early and saving")
                stop = True
                break
        if stop:
            break
    summary = {"groups_total": n_all, "zero_variance_groups": zero_var, "groups_trained": len(groups),
               "completions_learned_from": sum(len(g.token_ids) for g in groups), "steps": step,
               "naive": naive, **kw, "lr": cfg.training.lr, "epochs": epochs, "tasks_per_step": tps,
               "std_normalize": std_norm, "seconds": time.time() - T0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.dry_run or rl.get("save_in_dry_run", False):
        save_outputs(model, cfg, out_dir, export_merged=bool(rl.get("export_merged", True)))


# ------------------------------------------------------------------------------------------------
# DPO
# ------------------------------------------------------------------------------------------------


def run_dpo(cfg, rl, device, args) -> None:
    from bhaskera.trainer.optim import build_optimizer, build_scheduler
    out_dir = resolve(rl["out_dir"])
    pairs = []
    for s in rl["pairs"]:
        pairs += D.read_jsonl(resolve(s))
    lp = torch.load(resolve(rl["logprobs"]))["logprobs"]
    ref_field = rl.get("dpo_ref", "ref")                  # "ref" = base model, "old" = round-1 policy (round 2)
    for p in pairs:
        p["ref_c"] = float(lp[p["chosen_key"]][ref_field].sum())
        p["ref_r"] = float(lp[p["rejected_key"]][ref_field].sum())
    beta = float(rl.get("dpo_beta", 0.1))
    pps = int(rl.get("pairs_per_step", 16))
    ppm = int(rl.get("pairs_per_micro", 4))
    epochs = int(rl.get("epochs", 2))
    steps_per_epoch = math.ceil(len(pairs) / pps)
    cfg.training.max_steps = epochs * steps_per_epoch if not args.dry_run else 2
    log(f"DPO: {len(pairs)} pairs ({len({p['chosen_key'] for p in pairs} | {p['rejected_key'] for p in pairs})} "
        f"distinct completions), beta={beta}, reference={ref_field}; {epochs} passes x {steps_per_epoch} steps of {pps} pairs")
    model, _ = build_policy(cfg, rl, device)
    model.train()
    opt = build_optimizer(model, cfg.training)
    sched = build_scheduler(opt, cfg.training)
    pad = int(rl.get("pad_id", 0))
    met = Metrics(out_dir / "metrics.jsonl")
    step, stop = 0, False
    for epoch in range(epochs):
        for sp in D.batches(pairs, pps, seed=int(cfg.training.seed), epoch=epoch):
            if args.dry_run and step >= 2:
                stop = True
                break
            ts = time.time()
            agg = {"loss": 0.0, "margin": 0.0, "accuracy": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
            for s in range(0, len(sp), ppm):
                mb = sp[s: s + ppm]
                P = [p["prompt_ids"] for p in mb] * 2
                C = [p["chosen_ids"] for p in mb] + [p["rejected_ids"] for p in mb]
                flat, L = seq_logprobs(model, device, cfg, P, C, pad, grad=True)
                seq = sequence_sums(flat.float(), L)
                n = len(mb)
                ref_c = torch.tensor([p["ref_c"] for p in mb], device=device)
                ref_r = torch.tensor([p["ref_r"] for p in mb], device=device)
                loss, st = dpo_loss(seq[:n], seq[n:], ref_c, ref_r, beta=beta)
                (loss * n / len(sp)).backward()
                for k in agg:
                    agg[k] += float(st[k]) * n / len(sp)
            gn = torch.nn.utils.clip_grad_norm_(trainable(model), float(cfg.training.grad_clip or cfg.training.max_grad_norm))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            met.write({"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], **agg, "grad_norm": float(gn),
                       "pairs": len(sp), "sec": time.time() - ts})
            if time.time() - T0 > 60 * float(rl.get("time_limit_min", 34)):
                log("time limit reached: stopping early and saving")
                stop = True
                break
        if stop:
            break
    summary = {"pairs": len(pairs), "completions_learned_from": len({p['chosen_key'] for p in pairs} | {p['rejected_key'] for p in pairs}),
               "beta": beta, "reference": ref_field, "steps": step, "lr": cfg.training.lr, "epochs": epochs,
               "seconds": time.time() - T0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.dry_run or rl.get("save_in_dry_run", False):
        save_outputs(model, cfg, out_dir, export_merged=bool(rl.get("export_merged", True)))


# ------------------------------------------------------------------------------------------------
# Bonus: KTO on unpaired verifier labels (every scored completion, zero-variance groups included)
# ------------------------------------------------------------------------------------------------


def run_kto(cfg, rl, device, args) -> None:
    from bhaskera.trainer.optim import build_optimizer, build_scheduler
    out_dir = resolve(rl["out_dir"])
    groups = D.load_groups([{"path": resolve(s["path"]), "tag": s["tag"]} for s in rl["rollouts"]])
    lp = torch.load(resolve(rl["logprobs"]))["logprobs"]
    ref_field = rl.get("kto_ref", "ref")
    zv_all = sum(g.zero_variance for g in groups)
    if rl.get("drop_zero_variance", False):        # follow-up ablation: KTO on the same groups DPO/B2 can use
        groups = [g for g in groups if not g.zero_variance]
    items = [{"key": k, "prompt_ids": g.prompt_ids, "ids": t, "good": r > 0, "ref": float(lp[k][ref_field].sum())}
             for g in groups for k, t, r in zip(g.keys, g.token_ids, g.rewards)]
    n_d = sum(it["good"] for it in items)
    n_u = len(items) - n_d
    # KTO paper: keep w_D * n_D / (w_U * n_U) in [1, 4/3]; default w_U = 1, w_D = n_U / n_D (ratio exactly 1)
    w_u = float(rl.get("kto_w_undesirable", 1.0))
    w_d = float(rl.get("kto_w_desirable", n_u / max(n_d, 1) * w_u))
    beta = float(rl.get("kto_beta", 0.1))
    cps = int(rl.get("completions_per_step", 32))
    cpm = int(rl.get("completions_per_micro", 8))
    epochs = int(rl.get("epochs", 2))
    steps_per_epoch = math.ceil(len(items) / cps)
    cfg.training.max_steps = epochs * steps_per_epoch if not args.dry_run else 2
    log(f"KTO: {len(items)} completions ({n_d} desirable, {n_u} undesirable; {sum(g.zero_variance for g in groups)} "
        f"zero-variance groups INCLUDED), beta={beta}, w_D={w_d:.3g}, w_U={w_u:.3g}, reference={ref_field}; "
        f"{epochs} passes x {steps_per_epoch} steps of {cps}")
    model, _ = build_policy(cfg, rl, device)
    model.train()
    opt = build_optimizer(model, cfg.training)
    sched = build_scheduler(opt, cfg.training)
    pad = int(rl.get("pad_id", 0))
    met = Metrics(out_dir / "metrics.jsonl")
    step, stop = 0, False
    for epoch in range(epochs):
        for sp in D.batches(items, cps, seed=int(cfg.training.seed), epoch=epoch):
            if args.dry_run and step >= 2:
                stop = True
                break
            ts = time.time()
            # reference point z0: KL estimate on MISMATCHED (prompt, completion) pairs of this step -- completion
            # j with the prompt of item j+1 -- under the policy and the reference, no gradient (as in TRL)
            P_kl = [sp[(j + 1) % len(sp)]["prompt_ids"] for j in range(len(sp))]
            C_kl = [it["ids"] for it in sp]
            kl_terms = []
            for s in range(0, len(sp), cpm):
                flat, L = seq_logprobs(model, device, cfg, P_kl[s: s + cpm], C_kl[s: s + cpm], pad, grad=False)
                with model.disable_adapter():
                    rflat, _ = seq_logprobs(model, device, cfg, P_kl[s: s + cpm], C_kl[s: s + cpm], pad, grad=False)
                kl_terms.append(sequence_sums(flat.float(), L) - sequence_sums(rflat.float(), L))
            z0 = torch.cat(kl_terms).mean().clamp(min=0)
            agg = {"loss": 0.0, "reward_desirable": 0.0, "reward_undesirable": 0.0, "n_desirable": 0.0}
            rd_n = ru_n = 0
            for s in range(0, len(sp), cpm):
                mb = sp[s: s + cpm]
                flat, L = seq_logprobs(model, device, cfg, [it["prompt_ids"] for it in mb], [it["ids"] for it in mb],
                                       pad, grad=True)
                seq = sequence_sums(flat.float(), L)
                ref = torch.tensor([it["ref"] for it in mb], device=device)
                lab = torch.tensor([it["good"] for it in mb], device=device)
                loss, st = kto_loss(seq, ref, lab, z0, beta=beta, w_desirable=w_d, w_undesirable=w_u)
                (loss * len(mb) / len(sp)).backward()      # mean over the step's completions
                agg["loss"] += float(st["loss"]) * len(mb) / len(sp)
                nd = int(st["n_desirable"])
                agg["n_desirable"] += nd
                if nd:
                    agg["reward_desirable"] += float(st["reward_desirable"]) * nd
                    rd_n += nd
                if len(mb) - nd:
                    agg["reward_undesirable"] += float(st["reward_undesirable"]) * (len(mb) - nd)
                    ru_n += len(mb) - nd
            agg["reward_desirable"] = agg["reward_desirable"] / rd_n if rd_n else float("nan")
            agg["reward_undesirable"] = agg["reward_undesirable"] / ru_n if ru_n else float("nan")
            gn = torch.nn.utils.clip_grad_norm_(trainable(model), float(cfg.training.grad_clip or cfg.training.max_grad_norm))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            met.write({"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], **agg, "z0": float(z0),
                       "reward_gap": agg["reward_desirable"] - agg["reward_undesirable"],
                       "grad_norm": float(gn), "completions": len(sp), "sec": time.time() - ts})
            if time.time() - T0 > 60 * float(rl.get("time_limit_min", 34)):
                log("time limit reached: stopping early and saving")
                stop = True
                break
        if stop:
            break
    summary = {"completions_learned_from": len(items), "desirable": n_d, "undesirable": n_u,
               "zero_variance_groups_included": sum(g.zero_variance for g in groups), "zero_variance_groups_total": zv_all,
               "beta": beta,
               "w_desirable": w_d, "w_undesirable": w_u, "reference": ref_field, "steps": step, "lr": cfg.training.lr,
               "epochs": epochs, "seconds": time.time() - T0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.dry_run or rl.get("save_in_dry_run", False):
        save_outputs(model, cfg, out_dir, export_merged=bool(rl.get("export_merged", True)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="2 optimizer steps (or 2 groups for the prepass)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--purpose", default=None, help="text for the gpu_budget.csv row (default: config name)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="set a variable used in the config, e.g. --env R2_BEST=r2_dpo (instead of `export`)")
    args = ap.parse_args()
    for kv in args.env:
        k, _, v = kv.partition("=")
        os.environ[k] = v
    cfg, rl = load_cfg(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(cfg.training.seed))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        log(f"GPU {torch.cuda.get_device_name(0)}")
    stage = rl.get("stage")
    log(f"stage={stage} config={args.config} device={device} dry_run={args.dry_run}")
    outcome = "failed"
    try:
        {"prepass": run_prepass, "pg": run_pg, "dpo": run_dpo, "kto": run_kto}[stage](cfg, rl, device, args)
        outcome = "ok"
    except SystemExit as e:
        outcome = f"failed: {e}"[:120]
        raise
    except BaseException as e:
        outcome = f"failed: {type(e).__name__}"
        raise
    finally:
        record_budget(args, device, outcome)
    if device.type == "cuda":
        log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    log("done")


def record_budget(args, device, outcome: str) -> None:
    """One gpu_budget.csv row per real GPU run (failures included), when launched as a plain python command.
    scripts/gpu_job.sbatch writes its own row and sets LDLS_BUDGET_LOGGED=1 so the job is not counted twice."""
    if device.type != "cuda" or args.dry_run or os.environ.get("LDLS_BUDGET_LOGGED"):
        return
    gpu = torch.cuda.get_device_name(0).replace(",", " ")
    host = os.uname().nodename
    best = os.environ.get("R2_BEST") or os.environ.get("R1_BEST") or ""
    purpose = (args.purpose or Path(args.config).stem).replace(",", ";")
    row = (f"{time.strftime('%Y-%m-%d')},{purpose},{(time.time() - T0) / 60:.1f},{outcome.replace(',', ';')},"
           f"{os.environ.get('SLURM_JOB_ID', 'interactive')} ({gpu} {host}),{args.config},{best}\n")
    with (ROOT / "gpu_budget.csv").open("a") as f:
        f.write(row)
    log(f"gpu_budget.csv += {row.strip()}")


if __name__ == "__main__":
    main()
