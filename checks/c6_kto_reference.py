"""K1 (bonus, the KTO counterpart of C3): our KTO loss
  (a) equals 0.5 when pi_theta = pi_ref (log-ratio 0, reference point 0, unit weights), and
  (b) matches TRL's KTOTrainer (loss_type="kto", eqn 7 of the KTO paper) on 16 unpaired fixture examples
      within 1e-4, with the KL reference point estimated on the same mismatched (prompt, completion) pairs.
Tiny random Llama on CPU, like C3.

Fixtures: the 8 C3 pairs split into 16 unpaired examples (chosen -> desirable, rejected -> undesirable).
Mismatched pairs: prompt i with the completion of example i-1, which is exactly what rl/train.py's
run_kto does (completion j with the prompt of item j+1).  Both losses are computed on the token ids TRL
produced, with TRL's beta, weights, policy and reference model.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))
from rl import paths  # noqa: E402,F401
from rl.logprobs import completion_logprobs, sequence_sums  # noqa: E402
from rl.losses import kto_loss  # noqa: E402
from tiny import tiny_llama, tiny_tokenizer  # noqa: E402

FIXTURES = ROOT / "checks" / "fixtures" / "dpo_pairs.jsonl"
BETA = 0.1


def seq(model, P, C, pad):
    with torch.no_grad():
        return sequence_sums(*completion_logprobs(model, P, C, pad_id=pad))


def our_loss(policy, ref, rows, pad, w_d=1.0, w_u=1.0):
    P = [r["prompt_ids"] for r in rows]
    C = [r["completion_ids"] for r in rows]
    K = [r["KL_completion_ids"] for r in rows]
    z0 = (seq(policy, P, K, pad) - seq(ref, P, K, pad)).mean().clamp(min=0)
    lab = torch.tensor([bool(r["label"]) for r in rows])
    return kto_loss(seq(policy, P, C, pad), seq(ref, P, C, pad), lab, z0, beta=BETA, w_desirable=w_d, w_undesirable=w_u)


def main(out: Path | None = None) -> bool:
    from datasets import Dataset
    from trl import KTOConfig, KTOTrainer

    if not FIXTURES.exists():
        from c3_dpo_reference import build_fixtures
        build_fixtures()
    pairs = [json.loads(l) for l in FIXTURES.read_text().splitlines()]
    ex = []
    for p in pairs:
        ex.append({"prompt": p["prompt"], "completion": p["chosen"], "label": True})
        ex.append({"prompt": p["prompt"], "completion": p["rejected"], "label": False})
    tok = tiny_tokenizer()
    policy, ref = tiny_llama(seed=1), tiny_llama(seed=0)
    pad = tok.pad_token_id

    with tempfile.TemporaryDirectory() as td:
        cfg = KTOConfig(output_dir=td, beta=BETA, per_device_train_batch_size=len(ex), report_to=[], use_cpu=True,
                        bf16=False, fp16=False, max_length=None, dataloader_num_workers=0, remove_unused_columns=False)
        trainer = KTOTrainer(model=policy, ref_model=ref, args=cfg, train_dataset=Dataset.from_list(ex),
                             processing_class=tok)
        ds = trainer.train_dataset
        rows = [{"prompt_ids": ds[i]["prompt_ids"], "completion_ids": ds[i]["completion_ids"], "label": ds[i]["label"]}
                for i in range(len(ds))]
        for i, r in enumerate(rows):                        # mismatched pair: prompt i, completion i-1
            r["KL_completion_ids"] = rows[i - 1]["completion_ids"]

        same, _ = our_loss(ref, ref, rows, pad)
        ok_half = abs(float(same) - 0.5) < 1e-6

        batch = trainer.data_collator([dict(r) for r in rows])
        batch = {k: (v.to(trainer.accelerator.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        trainer.model.eval()
        with torch.no_grad():
            trl_loss = trainer.compute_loss(trainer.model, batch)
        trl_loss = float(trl_loss.detach() if torch.is_tensor(trl_loss) else trl_loss[0])
        w_d, w_u = float(trainer.desirable_weight), float(trainer.undesirable_weight)
        ours, st = our_loss(trainer.model, trainer.ref_model if trainer.ref_model is not None else ref, rows, pad, w_d, w_u)
        diff = abs(float(ours) - trl_loss)
        ok_trl = diff < 1e-4
        calc_kl = bool(getattr(trainer, "calculate_KL", True))

    res = {"check": "K1 KTO reference (bonus)", "beta": BETA, "n_examples": len(rows),
           "loss_when_policy_eq_ref": float(same), "expected": 0.5, "pass_half": ok_half,
           "trl_loss": trl_loss, "our_loss": float(ours), "abs_diff": diff, "pass_trl": ok_trl,
           "trl_calculate_KL": calc_kl, "z0": float(st["z0"]), "w_desirable": w_d, "w_undesirable": w_u,
           "trl_version": __import__("trl").__version__, "pass": ok_half and ok_trl}
    print(f"K1 (a) pi==ref: loss = {float(same):.8f} (expected 0.5) -> {'PASS' if ok_half else 'FAIL'}")
    print(f"K1 (b) TRL {res['trl_version']}: trl = {trl_loss:.8f}  ours = {float(ours):.8f}  |diff| = {diff:.2e}  "
          f"z0 = {float(st['z0']):.4g} (TRL calculate_KL={calc_kl}) -> {'PASS' if ok_trl else 'FAIL'}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return res["pass"]


if __name__ == "__main__":
    sys.exit(0 if main(ROOT / "results" / "checks" / "k1_kto.json") else 1)
