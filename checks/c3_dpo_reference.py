"""C3. DPO reference: (a) our DPO loss equals log 2 when pi_theta = pi_ref; (b) it matches TRL's
DPOTrainer on 8 fixture pairs within 1e-4.  Tiny random Llama on CPU.

Fixtures: 8 (prompt, chosen, rejected) triples built from the labelled completions of
lab/env/verifier_tests.txt -- for one task, a completion the verifier must accept (chosen) and one
it must reject (rejected).  They are written to checks/fixtures/dpo_pairs.jsonl.

To compare like with like, our loss is computed on exactly the token ids TRL produced
(prompt_ids / chosen_ids / rejected_ids of its processed dataset), with TRL's beta, its policy
and its reference model.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))
from rl import paths  # noqa: E402,F401
from rl.logprobs import completion_logprobs, sequence_sums  # noqa: E402
from rl.losses import dpo_loss  # noqa: E402
from tiny import tiny_llama, tiny_tokenizer  # noqa: E402

FIXTURES = ROOT / "checks" / "fixtures" / "dpo_pairs.jsonl"
BETA = 0.1


def build_fixtures() -> list[dict]:
    from _common import read_blocks  # lab/tools
    import sqlkit
    tasks = {t["task_id"]: t for t in sqlkit.load_tasks()}
    tests = read_blocks(paths.LAB_ENV / "verifier_tests.txt")
    good, bad = {}, {}
    for fields, body in tests:
        tid, expect = fields[1], fields[2]
        (good if expect == "expect=1" else bad).setdefault(tid, []).append(body)
    pairs = []
    for tid in sorted(set(good) & set(bad)):
        for g, b in zip(good[tid] * 8, bad[tid]):
            pairs.append({"task_id": tid, "prompt": f"Question: {tasks[tid]['question']}\nAnswer:\n",
                          "chosen": g, "rejected": b})
    pairs = pairs[:8]
    assert len(pairs) == 8, len(pairs)
    FIXTURES.parent.mkdir(parents=True, exist_ok=True)
    FIXTURES.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    return pairs


def our_loss(policy, ref, rows, pad_id):
    P = [r["prompt_ids"] for r in rows]
    C = [r["chosen_ids"] for r in rows]
    R = [r["rejected_ids"] for r in rows]
    with torch.no_grad():
        pc = sequence_sums(*completion_logprobs(policy, P, C, pad_id=pad_id))
        pr = sequence_sums(*completion_logprobs(policy, P, R, pad_id=pad_id))
        rc = sequence_sums(*completion_logprobs(ref, P, C, pad_id=pad_id))
        rr = sequence_sums(*completion_logprobs(ref, P, R, pad_id=pad_id))
    return dpo_loss(pc, pr, rc, rr, beta=BETA)


def main(out: Path | None = None) -> bool:
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    pairs = build_fixtures()
    tok = tiny_tokenizer()
    policy, ref = tiny_llama(seed=1), tiny_llama(seed=0)

    # (a) pi_theta == pi_ref  ->  loss = log 2 exactly (margin 0 for every pair)
    with tempfile.TemporaryDirectory() as td:
        cfg = DPOConfig(output_dir=td, beta=BETA, per_device_train_batch_size=8, per_device_eval_batch_size=8,
                        report_to=[], use_cpu=True, bf16=False, fp16=False, max_length=None, dataloader_num_workers=0,
                        remove_unused_columns=False)
        ds = Dataset.from_list([{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in pairs])
        trainer = DPOTrainer(model=policy, ref_model=ref, args=cfg, train_dataset=ds, processing_class=tok)
        rows = [trainer.train_dataset[i] for i in range(len(trainer.train_dataset))]
        pad = tok.pad_token_id

        same_loss, _ = our_loss(ref, ref, rows, pad)
        ok_log2 = abs(float(same_loss) - math.log(2)) < 1e-6

        # (b) policy != ref: TRL's loss on the same batch vs ours
        batch = trainer.data_collator([{k: r[k] for k in ("prompt_ids", "chosen_ids", "rejected_ids")} for r in rows])
        batch = {k: (v.to(trainer.accelerator.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        trainer.model.eval()
        with torch.no_grad():
            trl_loss = trainer.compute_loss(trainer.model, batch)
        trl_loss = float(trl_loss.detach() if torch.is_tensor(trl_loss) else trl_loss[0])
        ours, stats = our_loss(trainer.model, trainer.ref_model if trainer.ref_model is not None else ref, rows, pad)
        diff = abs(float(ours) - trl_loss)
        ok_trl = diff < 1e-4

    res = {"check": "C3 DPO reference", "beta": BETA, "n_pairs": len(rows),
           "loss_when_policy_eq_ref": float(same_loss), "log2": math.log(2), "pass_log2": ok_log2,
           "trl_loss": trl_loss, "our_loss": float(ours), "abs_diff": diff, "pass_trl": ok_trl,
           "our_margin": float(stats["margin"]), "our_accuracy": float(stats["accuracy"]),
           "trl_version": __import__("trl").__version__, "pass": ok_log2 and ok_trl}
    print(f"C3 (a) pi==ref: loss = {float(same_loss):.8f}  log2 = {math.log(2):.8f}  -> {'PASS' if ok_log2 else 'FAIL'}")
    print(f"C3 (b) TRL {res['trl_version']}: trl = {trl_loss:.8f}  ours = {float(ours):.8f}  |diff| = {diff:.2e}"
          f"  -> {'PASS' if ok_trl else 'FAIL'}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return res["pass"]


if __name__ == "__main__":
    sys.exit(0 if main(ROOT / "results" / "checks" / "c3.json") else 1)
