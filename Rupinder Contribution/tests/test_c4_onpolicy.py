"""C4: on-policy limit.  With mu = pi_old = pi_theta and no clipping active, the autograd gradient of B2 equals the
gradient of REINFORCE with a group baseline:  -(1 / sum|y_i|) * sum_i A_i * sum_t grad log pi_theta(y_t).

    python tests/test_c4_onpolicy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from losses.losses import gather_logprobs, group_advantages, pg_loss  # noqa: E402
from tiny_model import tiny_llama  # noqa: E402


def make_batch(N=3, G=4, prompt_len=6, max_new=7, vocab=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, T = N * G, prompt_len + max_new
    ids = torch.randint(0, vocab, (B, T), generator=g)
    lens = torch.randint(2, max_new + 1, (B,), generator=g)                    # completions of different lengths
    mask = torch.zeros(B, T - 1)
    for b in range(B):
        mask[b, prompt_len - 1: prompt_len - 1 + lens[b]] = 1.0                  # positions predicting completion tokens
    rewards = torch.randint(0, 2, (N, G), generator=g).float()
    rewards[0] = torch.tensor([1.0, 0.0, 0.0, 1.0])                              # make sure at least one group has signal
    return ids, mask, rewards


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


def main() -> int:
    torch.manual_seed(0)
    model = tiny_llama(vocab_size=500)
    model.train()
    ids, mask, rewards = make_batch()
    worst = 0.0
    for std_norm in (True, False):
        A = group_advantages(rewards, std_normalise=std_norm).view(-1)
        logp = gather_logprobs(model(input_ids=ids).logits[:, :-1], ids[:, 1:])
        frozen = logp.detach()
        out = pg_loss(logp, frozen, frozen, frozen, A, mask, eps=0.2, C=2.0, beta=0.02, naive=False)
        assert out.clip_frac.item() == 0.0 and abs(out.mean_ratio.item() - 1.0) < 1e-6
        g_b2 = grads(model, out.loss)

        logp = gather_logprobs(model(input_ids=ids).logits[:, :-1], ids[:, 1:])
        reinforce = -(A.unsqueeze(-1) * logp * mask).sum() / mask.sum()
        g_rf = grads(model, reinforce)

        diff = max((a - b).abs().max().item() for a, b in zip(g_b2, g_rf))
        scale = max(b.abs().max().item() for b in g_rf)
        worst = max(worst, diff)
        print(f"std-normalised A = {std_norm}:  max |grad B2 - grad REINFORCE| = {diff:.2e}   (max |grad| = {scale:.2e})")
    ok = worst < 1e-6
    print("C4", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def test_c4():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
