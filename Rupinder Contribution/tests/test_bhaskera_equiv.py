"""The Bhaskera-built policy must compute exactly what the earlier plain transformers + PEFT policy computed.

CPU, tiny random Llama (same architecture and vocabulary as Llama-3.2-1B), fp32, the project's own batch builder
(left padding + the A2 pruning mask).  Checks:
  (a) base model, Bhaskera vs plain: same token log-probs
  (b) a trained-looking adapter loaded into the Bhaskera LoRA vs PEFT's own loader: same log-probs
  (c) Bhaskera model with its adapter disabled == base (this is how pi_ref is computed)
  (d) same LoRA targets and trainable-parameter count (r = 16, alpha = 32, attention + MLP)

    python tests/test_bhaskera_equiv.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from data import Seq, make_batch  # noqa: E402
from model_utils import LORA_TARGETS, _dry_run_model_dir, build_policy, token_logprobs  # noqa: E402


def batch(device):
    g = torch.Generator().manual_seed(0)
    seqs = []
    for j, (n_p, n_c) in enumerate([(30, 7), (30, 12), (30, 4)]):
        p = torch.randint(0, 128000, (n_p,), generator=g).tolist()
        c = torch.randint(0, 128000, (n_c,), generator=g).tolist()
        seqs.append(Seq("T", j, p, c, 20, [[3, 8], [12, 15]], [0.0] * n_c))
    return make_batch(seqs, device)


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main() -> int:
    dev = torch.device("cpu")
    torch.manual_seed(0)
    b = batch(dev)
    path = _dry_run_model_dir("sdpa")

    with torch.no_grad():
        plain_base = build_policy(path, "none", "sdpa", dev, False, lora=False, stack="plain")
        bh_base = build_policy(path, "none", "sdpa", dev, False, lora=False, stack="bhaskera")
        d_a = (token_logprobs(plain_base, b) - token_logprobs(bh_base, b)).abs().max().item()

    # a non-trivial adapter: PEFT LoRA with random B (B = 0 at init would make every check trivially pass)
    from peft import LoraConfig, PeftModel, get_peft_model
    plain = get_peft_model(build_policy(path, "none", "sdpa", dev, False, lora=False, stack="plain"),
                           LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                      bias="none", task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in plain.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    adir = Path(tempfile.mkdtemp()) / "adapter"
    plain.save_pretrained(str(adir))

    ref = PeftModel.from_pretrained(build_policy(path, "none", "sdpa", dev, False, lora=False, stack="plain"), str(adir))
    bh = build_policy(path, "none", "sdpa", dev, False, lora=True, init_adapter=str(adir), trainable=True, stack="bhaskera")
    bh_fresh = build_policy(path, "none", "sdpa", dev, False, lora=True, trainable=True, stack="bhaskera")
    with torch.no_grad():
        lp_ref, lp_bh = token_logprobs(ref, b), token_logprobs(bh, b)
        d_b = (lp_ref - lp_bh).abs().max().item()
        moved = (lp_bh - token_logprobs(bh_base, b)).abs().max().item()
        with bh.disable_adapter():
            d_c = (token_logprobs(bh, b) - token_logprobs(bh_base, b)).abs().max().item()
    targets = sorted(bh.peft_config["default"].target_modules)
    d_d = (n_trainable(bh_fresh), n_trainable(plain))

    print(f"(a) base model, Bhaskera vs plain:               max |diff log-prob| = {d_a:.2e}")
    print(f"(b) adapter loaded, Bhaskera vs PEFT loader:      max |diff log-prob| = {d_b:.2e}"
          f"   (the adapter itself moves log-probs by up to {moved:.2e})")
    print(f"(c) Bhaskera, adapter disabled vs base:          max |diff log-prob| = {d_c:.2e}")
    print(f"(d) LoRA targets {targets}; trainable params Bhaskera {d_d[0]:,} / plain {d_d[1]:,}")
    ok = d_a < 1e-5 and d_b < 1e-5 and d_c < 1e-5 and moved > 1e-3 and d_d[0] == d_d[1] \
        and targets == sorted(LORA_TARGETS)
    print("Bhaskera equivalence", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def test_bhaskera_equiv():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
