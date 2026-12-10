"""Part B: the two losses, written from scratch in PyTorch (TRL is used only as a reference in C3).

Both losses work on flat per-token tensors, so the same code runs the toy bandit (C2), the
tiny-model checks (C3, C4) and the GPU trainer.

Notation (per completion i of a task, per completion token t):
    logp      log pi_theta(y_t | x, y_<t)          requires grad
    old_lp    log pi_old(y_t | ...)                 policy at the start of the round (prepass, bf16)
    mu_lp     log mu(y_t | ...)                     behaviour policy: the llama.cpp Q4_K_M sampler
    ref_lp    log pi_ref(y_t | ...)                 reference for the KL term (base model)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# ------------------------------------------------------------------------------------------
# B1. DPO
# ------------------------------------------------------------------------------------------


def dpo_loss(pol_chosen: torch.Tensor, pol_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float = 0.1) -> tuple[torch.Tensor, dict]:
    """L = -log sigmoid(beta * [(log pi(y+) - log ref(y+)) - (log pi(y-) - log ref(y-))]), mean over pairs.

    Inputs are SEQUENCE log-probabilities (sum over completion tokens), shape [n_pairs].
    Returns the loss and the logged quantities: implicit reward margin and preference accuracy.
    """
    chosen_reward = beta * (pol_chosen - ref_chosen)          # implicit rewards r_hat = beta log pi/ref
    rejected_reward = beta * (pol_rejected - ref_rejected)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin).mean()
    stats = {
        "loss": loss.detach(),
        "margin": margin.detach().mean(),
        "accuracy": (margin.detach() > 0).float().mean(),
        "chosen_reward": chosen_reward.detach().mean(),
        "rejected_reward": rejected_reward.detach().mean(),
    }
    return loss, stats


# ------------------------------------------------------------------------------------------
# B2. Off-policy clipped policy gradient
# ------------------------------------------------------------------------------------------


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6, std_normalize: bool = True) -> torch.Tensor:
    """A_i = (r_i - mean r) / (std r + eps) within one task's group of G completions.

    std_normalize=False gives the Dr. GRPO variant A_i = r_i - mean r (an ablation option).
    The population std (unbiased=False) is used, as in GRPO implementations.
    """
    centered = rewards - rewards.mean()
    if not std_normalize:
        return centered
    return centered / (rewards.std(unbiased=False) + eps)


def kl_k3(logp: torch.Tensor, ref_lp: torch.Tensor) -> torch.Tensor:
    """Schulman's k3 estimator of KL(pi_theta || pi_ref) per token: exp(d) - d - 1 with d = ref - logp.

    Non-negative, unbiased when y ~ pi_theta.  Here y comes from mu, so it is an approximation whose
    bias is of the order of the mu/pi gap (stated in the report).
    """
    d = ref_lp - logp
    return torch.exp(d) - d - 1.0


def pg_loss(logp: torch.Tensor, old_lp: torch.Tensor, mu_lp: torch.Tensor, ref_lp: torch.Tensor | None,
            adv: torch.Tensor, n_tokens_total: int | float, *, clip_eps: float = 0.2, trunc_c: float = 2.0,
            kl_beta: float = 0.02, naive: bool = False) -> tuple[torch.Tensor, dict]:
    """L = -1/sum|y_i| * sum_{i,t} w_t * min(rho_t A_i, clip(rho_t, 1-eps, 1+eps) A_i) + beta * KL_k3.

        rho_t = pi_theta(y_t) / pi_old(y_t)               trust region around the round's start policy
        w_t   = sg[ min(pi_old(y_t) / mu(y_t), C) ]       truncated IS weight, corrects mu -> pi_old

    naive=True is the required ablation: w_t = 1 and pi_old := mu (quantisation noise then decides
    which tokens are clipped, because rho != 1 at the very first step).

    All per-token tensors are flat [N] over the micro-batch's completion tokens; `adv` is the
    per-token advantage (A_i broadcast over the tokens of completion i).  `n_tokens_total` is
    sum_i |y_i| over the WHOLE optimizer step, so micro-batch losses add up to the step loss.
    """
    if naive:
        old_lp = mu_lp
        w = torch.ones_like(logp)
        log_ratio_old_mu = torch.zeros_like(logp)
    else:
        log_ratio_old_mu = (old_lp - mu_lp).detach()
        w = torch.clamp(torch.exp(log_ratio_old_mu), max=trunc_c)
    w = w.detach()
    log_rho = logp - old_lp.detach()
    rho = torch.exp(log_rho)
    unclipped = rho * adv
    clipped = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    surr = torch.minimum(unclipped, clipped)
    pg = -(w * surr).sum() / n_tokens_total

    kl_tok = kl_k3(logp, ref_lp.detach()) if ref_lp is not None else torch.zeros_like(logp)
    kl = kl_tok.sum() / n_tokens_total
    loss = pg + kl_beta * kl

    with torch.no_grad():
        # the clipped branch is the active one (gradient 0) when rho left the region in A's direction
        clip_active = ((adv > 0) & (rho > 1 + clip_eps)) | ((adv < 0) & (rho < 1 - clip_eps))
        n = max(logp.numel(), 1)
        stats = {
            "pg_loss": pg.detach(),
            "kl": kl.detach(),                                    # contribution to the step mean
            "kl_tok_sum": kl_tok.detach().sum(),
            "clip_count": clip_active.float().sum(),
            "rho_out_count": ((rho < 1 - clip_eps) | (rho > 1 + clip_eps)).float().sum(),
            "w_sum": w.sum(),
            "trunc_count": (torch.exp(log_ratio_old_mu) > trunc_c).float().sum() if not naive else torch.tensor(0.0),
            "rho_sum": rho.detach().sum(),
            "abs_log_rho_max": log_rho.detach().abs().max() if logp.numel() else torch.tensor(0.0),
            "n_tok": torch.tensor(float(n)),
        }
    return loss, stats


def reinforce_loss(logp: torch.Tensor, adv: torch.Tensor, n_tokens_total: int | float) -> torch.Tensor:
    """REINFORCE with a group baseline: -1/sum|y_i| * sum_{i,t} A_i log pi(y_t).  Used only by C4."""
    return -(adv * logp).sum() / n_tokens_total


# ------------------------------------------------------------------------------------------
# Bonus: KTO (Ethayarajh et al., 2024; Lec26) on UNPAIRED verifier labels
# ------------------------------------------------------------------------------------------


def kto_loss(pol: torch.Tensor, ref: torch.Tensor, desirable: torch.Tensor, kl_ref_point: torch.Tensor,
             beta: float = 0.1, w_desirable: float = 1.0, w_undesirable: float = 1.0) -> tuple[torch.Tensor, dict]:
    """KTO, eqn (7) of the paper (the `loss_type="kto"` branch of TRL's KTOTrainer).

        r(x, y) = log pi(y|x) - log ref(y|x)                          sequence-level log-ratio
        z0      = max(0, E_{x', y mismatched}[log pi(y|x') - log ref(y|x')])   reference point, no gradient
        desirable   (reward 1): w_D * (1 - sigmoid(beta * (r - z0)))
        undesirable (reward 0): w_U * (1 - sigmoid(beta * (z0 - r)))
        loss = mean over all completions of the batch

    Unlike DPO it needs no pairs: every scored completion is a training example, including the ones in
    zero-variance groups (8/8 wrong answers are 8 undesirable examples).  `pol`, `ref` are sequence sums
    [n]; `desirable` is a bool [n]; `kl_ref_point` is the (detached, clamped) z0.
    """
    z0 = kl_ref_point.detach().clamp(min=0)
    r = pol - ref
    d = desirable.bool()
    loss_d = w_desirable * (1 - torch.sigmoid(beta * (r[d] - z0)))
    loss_u = w_undesirable * (1 - torch.sigmoid(beta * (z0 - r[~d])))
    loss = torch.cat([loss_d, loss_u]).mean()
    with torch.no_grad():
        stats = {"loss": loss.detach(), "z0": z0,
                 "reward_desirable": (beta * r[d]).mean() if d.any() else torch.tensor(float("nan")),
                 "reward_undesirable": (beta * r[~d]).mean() if (~d).any() else torch.tensor(float("nan")),
                 "n_desirable": d.sum().float(), "n_undesirable": (~d).sum().float()}
    return loss, stats
