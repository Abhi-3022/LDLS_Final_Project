"""C2: toy bandit.  A softmax policy over 5 actions, trained only on samples from a FIXED, DIFFERENT behaviour
policy mu, must converge to the best action under B2 (off-policy clipped policy gradient).  DPO on pairs mined
from the same mu-samples must also prefer the best action.

    python tests/test_c2_bandit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from losses.losses import dpo_loss, group_advantages, pg_loss  # noqa: E402

# Binary reward, like the verifier: only action 3 is "correct".
# (With graded rewards and a mu this far off, truncation at C = 2 biases the fixed point: the group baseline is the
#  mean reward under mu, so every action better than that mean is pushed up, and the best action's push is capped at
#  C * mu(best).  The truncated estimator is biased by design (IMPALA / V-trace); see the report.)
REWARD = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])      # best action: 3
BEST = 3
MU = torch.softmax(torch.tensor([2.0, 1.0, 0.0, -1.0, 0.5]), dim=0)   # mu puts only ~3% on the best action


def run_pg(naive: bool = False, beta: float = 0.02, rounds: int = 300, groups: int = 16, G: int = 8, passes: int = 2, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)                       # pi_0 = uniform = pi_ref
    ref = torch.log_softmax(torch.zeros(5), 0)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(rounds):
        with torch.no_grad():
            logp_old_all = torch.log_softmax(theta, 0)
        a = torch.multinomial(MU, groups * G, replacement=True, generator=g).view(groups, G)
        A = group_advantages(REWARD[a]).view(-1)
        a = a.view(-1, 1)                                             # each completion is one "token"
        mask = torch.ones_like(a, dtype=torch.float32)
        for _ in range(passes):
            logp = torch.log_softmax(theta, 0)
            out = pg_loss(logp[a], logp_old_all[a], torch.log(MU)[a], ref[a], A, mask,
                          eps=0.2, C=2.0, beta=beta, naive=naive)
            opt.zero_grad()
            out.loss.backward()
            opt.step()
    return torch.softmax(theta.detach(), 0)


def run_dpo(steps: int = 300, pairs: int = 64, beta: float = 0.5, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)
    ref = torch.log_softmax(torch.zeros(5), 0)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(steps):
        x = torch.multinomial(MU, pairs, replacement=True, generator=g)
        y = torch.multinomial(MU, pairs, replacement=True, generator=g)
        keep = REWARD[x] != REWARD[y]
        x, y = x[keep], y[keep]
        win = torch.where(REWARD[x] > REWARD[y], x, y)
        lose = torch.where(REWARD[x] > REWARD[y], y, x)
        logp = torch.log_softmax(theta, 0)
        out = dpo_loss(logp[win], logp[lose], ref[win], ref[lose], beta=beta)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
    return torch.softmax(theta.detach(), 0)


# With the brief's beta = 0.02 the policy settles near pi(best) ~ 0.75-0.8, not 1: the k3 KL term is averaged over
# tokens sampled from mu (mostly action 0) without importance weights, so it keeps pulling the policy back toward the
# uniform reference on exactly the actions mu over-samples.  With beta = 0 it goes to the best action.
def test_c2_pg_converges_to_best_action():
    pi = run_pg(beta=0.02)
    assert int(pi.argmax()) == BEST and pi[BEST] > 0.5, pi
    pi0 = run_pg(beta=0.0)
    assert pi0[BEST] > 0.95, pi0


def test_c2_dpo_prefers_best_action():
    pi = run_dpo()
    assert int(pi.argmax()) == BEST, pi


if __name__ == "__main__":
    print("mu   =", [round(v, 3) for v in MU.tolist()])
    pi = run_pg(beta=0.02)
    print("B2 (beta=0.02) pi =", [round(v, 3) for v in pi.tolist()], "-> best action prob", round(pi[BEST].item(), 3))
    pi0 = run_pg(beta=0.0)
    print("B2 (beta=0)    pi =", [round(v, 3) for v in pi0.tolist()], "-> best action prob", round(pi0[BEST].item(), 3))
    pn = run_pg(naive=True)
    print("naive pi =", [round(v, 3) for v in pn.tolist()], "(ablation, not part of the check)")
    pd = run_dpo()
    print("DPO  pi =", [round(v, 3) for v in pd.tolist()])
    ok = int(pi.argmax()) == BEST and pi[BEST] > 0.5 and pi0[BEST] > 0.95 and int(pd.argmax()) == BEST
    print("C2", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
