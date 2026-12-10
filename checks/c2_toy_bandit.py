"""C2. Toy bandit: B2 learns the best arm from a FIXED, DIFFERENT behaviour policy mu; DPO on pairs
from the same bandit prefers the right arm.

5 arms with Bernoulli rewards p = [0.10, 0.30, 0.20, 0.50, 0.90]; arm 4 is best.
mu = [0.35, 0.30, 0.20, 0.10, 0.05] puts the LEAST mass on the best arm, so learning it requires
the importance weights to do their job.  pi_theta = softmax(theta), theta starts at 0 (uniform).

Each round: draw N groups of G arms from mu, set pi_old = pi_theta (frozen), run 2 passes of B2
(eps=0.2, C=2, beta=0 -- no reference model in a bandit), exactly as the LLM trainer does.
The naive variant (w=1, pi_old=mu) is run too, for comparison.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.losses import dpo_loss, group_advantages, pg_loss  # noqa: E402

P_REWARD = torch.tensor([0.10, 0.30, 0.20, 0.50, 0.90])
MU = torch.tensor([0.35, 0.30, 0.20, 0.10, 0.05])
BEST = 4


def run_b2(naive: bool = False, rounds: int = 40, groups: int = 64, G: int = 8, lr: float = 0.1,
           seed: int = 0, trunc_c: float = 2.0) -> dict:
    g = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    curve = []
    for _ in range(rounds):
        acts = torch.multinomial(MU.expand(groups, 5), G, replacement=True, generator=g)       # [groups, G]
        rew = torch.bernoulli(P_REWARD[acts], generator=g)
        adv = torch.stack([group_advantages(r) for r in rew])                                   # [groups, G]
        keep = rew.std(dim=1) > 0                                                               # zero-variance groups teach nothing
        acts, adv = acts[keep].reshape(-1), adv[keep].reshape(-1)
        with torch.no_grad():
            old_lp = torch.log_softmax(theta, -1)[acts]
        mu_lp = torch.log(MU)[acts]
        for _pass in range(2):
            logp = torch.log_softmax(theta, -1)[acts]
            loss, _ = pg_loss(logp, old_lp, mu_lp, None, adv, n_tokens_total=len(acts),
                              clip_eps=0.2, trunc_c=trunc_c, kl_beta=0.0, naive=naive)
            opt.zero_grad()
            loss.backward()
            opt.step()
        curve.append(torch.softmax(theta.detach(), -1)[BEST].item())
    pi = torch.softmax(theta.detach(), -1)
    return {"pi": pi.tolist(), "argmax": int(pi.argmax()), "pi_best": pi[BEST].item(), "curve_pi_best": curve,
            "expected_reward": float((pi * P_REWARD).sum())}


def run_dpo(n_pairs_rounds: int = 300, groups: int = 64, G: int = 8, beta: float = 0.1, lr: float = 0.05,
            seed: int = 0) -> dict:
    """Pairs (winner arm, loser arm) mined from mu-groups exactly as mine_pairs.py does (r=1 vs r=0)."""
    g = torch.Generator().manual_seed(seed + 1)
    acts = torch.multinomial(MU.expand(groups * 8, 5), G, replacement=True, generator=g)
    rew = torch.bernoulli(P_REWARD[acts], generator=g)
    win, lose = [], []
    for a, r in zip(acts, rew):
        good, bad = a[r > 0], a[r == 0]
        for k in range(min(len(good), len(bad), 2)):
            win.append(int(good[k]))
            lose.append(int(bad[k]))
    win, lose = torch.tensor(win), torch.tensor(lose)
    theta = torch.zeros(5, requires_grad=True)
    ref = torch.log_softmax(torch.zeros(5), -1)                           # pi_ref = uniform start
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(n_pairs_rounds):
        lp = torch.log_softmax(theta, -1)
        loss, st = dpo_loss(lp[win], lp[lose], ref[win], ref[lose], beta=beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
    pi = torch.softmax(theta.detach(), -1)
    return {"pi": pi.tolist(), "argmax": int(pi.argmax()), "n_pairs": len(win), "final_loss": float(st["loss"]),
            "final_accuracy": float(st["accuracy"])}


def main(out: Path | None = None) -> bool:
    b2 = run_b2(naive=False, rounds=100, trunc_c=2.0)            # project setting C = 2
    b2_big_c = run_b2(naive=False, rounds=100, trunc_c=20.0)     # C >= max pi/mu = 1/mu(best): no truncation bias
    nv = run_b2(naive=True, rounds=100)
    dpo = run_dpo()
    ok_conv = b2_big_c["argmax"] == BEST and b2_big_c["pi_best"] > 0.95
    ok_c2 = b2["argmax"] == BEST
    ok_dpo = dpo["argmax"] == BEST
    res = {"check": "C2 toy bandit", "mu": MU.tolist(), "p_reward": P_REWARD.tolist(), "best_arm": BEST,
           "B2_C2": b2, "B2_C20": b2_big_c, "B2_naive": nv, "DPO": dpo,
           "pass_B2_converges": ok_conv, "pass_B2_C2_argmax": ok_c2, "pass_DPO": ok_dpo,
           "pass": ok_conv and ok_c2 and ok_dpo,
           "note": ("With mu fixed and far from pi, truncation at C=2 has a biased fixed point (V-trace: the update "
                    "weights arm a by min(pi(a), C mu(a))), so pi keeps mass on the second-best arm; C >= 1/mu(best) "
                    "removes the bias and B2 converges to the best arm. The naive variant (w=1, pi_old=mu) optimises "
                    "the wrong objective and settles on a bad arm.")}
    print(f"C2 B2 C=20 : pi(best) = {b2_big_c['pi_best']:.3f}  argmax = {b2_big_c['argmax']}  -> {'PASS' if ok_conv else 'FAIL'} (converges)")
    print(f"C2 B2 C=2  : pi(best) = {b2['pi_best']:.3f}  argmax = {b2['argmax']}  -> {'PASS' if ok_c2 else 'FAIL'} (argmax; truncation-biased fixed point)")
    print(f"C2 naive   : pi(best) = {nv['pi_best']:.3f}  argmax = {nv['argmax']}  (ignores mu: wrong arm)")
    print(f"C2 DPO     : pi = {[round(x, 3) for x in dpo['pi']]}  argmax = {dpo['argmax']}  pairs = {dpo['n_pairs']}"
          f"  -> {'PASS' if ok_dpo else 'FAIL'}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return res["pass"]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.exit(0 if main(root / "results" / "checks" / "c2.json") else 1)
