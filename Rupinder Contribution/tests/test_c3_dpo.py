"""C3: DPO reference checks, on CPU with a tiny model.

  (1) loss == log 2 when pi_theta == pi_ref
  (2) our dpo_loss matches TRL DPOTrainer on 8 fixture pairs within 1e-4 (TRL used only as a reference)

    python tests/test_c3_dpo.py
"""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from losses.losses import dpo_loss, gather_logprobs, sequence_logprobs  # noqa: E402
from tiny_model import tiny_llama  # noqa: E402

TOKENIZER = ROOT / "models" / "Llama-3.2-1B-Instruct"
BETA = 0.1

# 8 fixture pairs in the shape of the project's data: same prompt, a correct and a wrong SQL answer
FIXTURES = [
    ("How many BTech students are from Punjab?",
     "```sql\nSELECT COUNT(*) FROM students WHERE program = 'BTech' AND home_state = 'Punjab'\n```",
     "```sql\nSELECT 18\n```"),
    ("List the names of PhD students admitted in 2023.",
     "```sql\nSELECT name FROM students WHERE program = 'PhD' AND batch_year = 2023\n```",
     "```sql\nSELECT name FROM students WHERE program = 'PhD'\n```"),
    ("What is the average CGPA of MTech students?",
     "```sql\nSELECT AVG(cgpa) FROM students WHERE program = 'MTech'\n```",
     "```sql\nSELECT MAX(cgpa) FROM students WHERE program = 'MTech'\n```"),
    ("Give the names of every Professor who joined after 2015.",
     "```sql\nSELECT name FROM faculty WHERE designation = 'Professor' AND join_year > 2015\n```",
     "```sql\nSELECT * FROM faculty WHERE join_year > 2015\n```"),
    ("Count the 4-credit PG courses.",
     "```sql\nSELECT COUNT(*) FROM courses WHERE credits = 4 AND level = 'PG'\n```",
     "Four-credit PG courses are counted with COUNT."),
    ("Which hostel has the most BTech students?",
     "```sql\nSELECT hostel FROM students WHERE program = 'BTech' GROUP BY hostel ORDER BY COUNT(*) DESC LIMIT 1\n```",
     "```sql\nSELECT hostel FROM students LIMIT 1\n```"),
    ("List the titles of UG courses.",
     "```sql\nSELECT title FROM courses WHERE level = 'UG'\n```",
     "```sql\nSELECT title, code FROM courses WHERE level = 'UG'\n```"),
    ("How many students are in the Nilgiri hostel?",
     "```sql\nSELECT COUNT(*) FROM students WHERE hostel = 'Nilgiri'\n```",
     "```sql\nSELECT COUNT(*) FROM students\n```"),
]


def _perturbed(model, scale=0.05, seed=1):
    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def batch_logps(model, input_ids, attention_mask, completion_mask):
    """Sequence log-probabilities of the completion tokens, our way: logits[:, t] predicts input_ids[:, t+1]."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    lp = gather_logprobs(logits[:, :-1], input_ids[:, 1:])
    return sequence_logprobs(lp, completion_mask[:, 1:].to(lp.dtype))


def check_log2(model, batch):
    with torch.no_grad():
        lp = batch_logps(model, batch["input_ids"], batch["attention_mask"], batch["completion_mask"])
    c, r = lp.chunk(2)
    out = dpo_loss(c, r, c, r, beta=BETA)
    return abs(out.loss.item() - math.log(2))


def trl_reference(policy, ref, tok):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": q}],
                             "chosen": [{"role": "assistant", "content": c}],
                             "rejected": [{"role": "assistant", "content": r}]} for q, c, r in FIXTURES])
    with tempfile.TemporaryDirectory() as d:
        args = DPOConfig(output_dir=d, beta=BETA, loss_type=["sigmoid"], per_device_train_batch_size=8,
                         report_to=[], use_cpu=True, bf16=False, fp16=False, max_length=None,
                         precompute_ref_log_probs=False, dataloader_num_workers=0, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tr = DPOTrainer(model=policy, ref_model=ref, args=args, train_dataset=ds, processing_class=tok)
        batch = next(iter(tr.get_train_dataloader()))
        policy.eval()
        with torch.no_grad():
            trl_loss = tr.compute_loss(policy, batch).item()
    return trl_loss, batch


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    ref = tiny_llama()
    policy = _perturbed(ref)

    trl_loss, batch = trl_reference(policy, ref, tok)
    batch = {k: v for k, v in batch.items() if torch.is_tensor(v)}
    with torch.no_grad():
        pc, pr = batch_logps(policy, batch["input_ids"], batch["attention_mask"], batch["completion_mask"]).chunk(2)
        rc, rr = batch_logps(ref, batch["input_ids"], batch["attention_mask"], batch["completion_mask"]).chunk(2)
    ours = dpo_loss(pc, pr, rc, rr, beta=BETA)
    diff = abs(ours.loss.item() - trl_loss)
    d2 = check_log2(ref, batch)
    print(f"(1) pi_theta == pi_ref: loss - log 2 = {d2:.2e}")
    print(f"(2) 8 fixture pairs: ours {ours.loss.item():.6f}   TRL {trl_loss:.6f}   |diff| = {diff:.2e}"
          f"   (margin {ours.margin.item():+.4f}, accuracy {ours.accuracy.item():.2f})")
    ok = d2 < 1e-6 and diff < 1e-4
    print("C3", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def test_c3():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
