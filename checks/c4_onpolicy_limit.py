"""C4. On-policy limit: with mu = pi_old = pi_theta and no clipping active, the autograd gradient of B2
equals the gradient of REINFORCE with a group baseline,  -1/sum|y_i| sum_{i,t} A_i grad log pi(y_t).

Why it must hold: at mu = pi_old = pi_theta, w_t = 1 (below C) and rho_t = 1, so the clip is
inactive and d(rho_t A)/d theta = A grad log pi(y_t).  With pi_ref = pi_theta the k3 KL term has
zero gradient too (d/dx (e^x - x - 1) = 0 at x = 0), so it is checked both with beta = 0 and 0.02.

Tiny random Llama on CPU, two prompts x G = 4 completions of random tokens, binary rewards.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))
from rl.logprobs import completion_logprobs  # noqa: E402
from rl.losses import group_advantages, pg_loss, reinforce_loss  # noqa: E402
from tiny import tiny_llama  # noqa: E402


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def main(out: Path | None = None) -> bool:
    torch.manual_seed(0)
    model = tiny_llama(seed=3).double()
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(3, 32000, (int(torch.randint(5, 12, (1,), generator=g)),), generator=g).tolist()
               for _ in range(2)]
    G = 4
    P, C, R = [], [], []
    for gi, p in enumerate(prompts):
        rewards = torch.tensor([1.0, 0.0, 1.0, 0.0]) if gi == 0 else torch.tensor([0.0, 0.0, 1.0, 0.0])
        for i in range(G):
            P.append(p)
            C.append(torch.randint(3, 32000, (int(torch.randint(3, 9, (1,), generator=g)),), generator=g).tolist())
        R.append(rewards)
    adv_seq = torch.cat([group_advantages(r) for r in R]).double()
    lengths = torch.tensor([len(c) for c in C])
    adv_tok = torch.repeat_interleave(adv_seq, lengths)
    n_tok = int(lengths.sum())

    results = {}
    ok = True
    for beta in (0.0, 0.02):
        logp, _ = completion_logprobs(model, P, C)
        frozen = logp.detach()
        loss_b2, st = pg_loss(logp, old_lp=frozen, mu_lp=frozen, ref_lp=frozen, adv=adv_tok, n_tokens_total=n_tok,
                              clip_eps=0.2, trunc_c=2.0, kl_beta=beta, naive=False)
        g_b2 = grads(model, loss_b2)
        logp2, _ = completion_logprobs(model, P, C)
        g_rf = grads(model, reinforce_loss(logp2, adv_tok, n_tok))
        max_abs = max((g_b2[n] - g_rf[n]).abs().max().item() for n in g_rf)
        max_ref = max(g_rf[n].abs().max().item() for n in g_rf)
        rel = max_abs / max(max_ref, 1e-30)
        passed = rel < 1e-9 and float(st["clip_count"]) == 0
        ok &= passed
        results[f"beta={beta}"] = {"max_abs_grad_diff": max_abs, "max_abs_grad": max_ref, "relative": rel,
                                   "clip_active_tokens": float(st["clip_count"]), "pass": passed}
        print(f"C4 beta={beta}: max|g_B2 - g_REINFORCE| = {max_abs:.3e}  (max|g| = {max_ref:.3e}, rel {rel:.1e})"
              f"  clip-active tokens = {int(st['clip_count'])}  -> {'PASS' if passed else 'FAIL'}")
    res = {"check": "C4 on-policy limit", "dtype": "float64", "n_completions": len(C), "n_tokens": n_tok,
           "results": results, "pass": ok}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(ROOT / "results" / "checks" / "c4.json") else 1)
