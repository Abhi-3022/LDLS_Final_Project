"""Part B: the two losses of the Final Project, written from scratch in PyTorch.

B1  DPO on length-matched pairs (x, y+, y-):
        L = -log sigmoid( beta * [ (log pi(y+|x) - log ref(y+|x)) - (log pi(y-|x) - log ref(y-|x)) ] )

B2  Off-policy clipped policy gradient (group-normalised advantage, two ratios):
        A_i   = (r_i - mean r) / (std r + eps)
        rho_t = pi_theta / pi_old                      (trust region around the policy at the start of the round)
        w_t   = stopgrad[ min(pi_old / mu, C) ]        (truncated importance weight: data came from mu, not pi_old)
        L     = -(1 / sum_i |y_i|) * sum_{i,t} w_t * min(rho_t A_i, clip(rho_t, 1-eps, 1+eps) A_i)  +  beta * KL
        KL    = k3 estimator of KL(pi_theta || pi_ref), per token, averaged with the same 1/sum|y_i| weights:
                k3 = exp(ref - theta) - (ref - theta) - 1
    Defaults from the brief: eps = 0.2, C = 2, beta = 0.02 (2 passes per round's data: set in the trainer).

    naive=True is the required ablation: w_t = 1 and pi_old = mu (the mismatch is ignored, mu goes inside the clip).

Every tensor of per-token log-probabilities has shape [B, T] and is paired with a 0/1 mask of the same shape that
marks completion tokens.  Log-probabilities are of the SAMPLED tokens under each policy (gathered, not full vocab).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------------
def gather_logprobs(logits: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """log softmax(logits / T)[targets].  logits [B, T, V] (already aligned: logits[:, t] predicts targets[:, t])."""
    logp = F.log_softmax(logits.float() / temperature, dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def sequence_logprobs(token_logps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of completion-token log-probabilities per sequence: [B, T] -> [B]."""
    return (token_logps * mask).sum(dim=-1)


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6, std_normalise: bool = True) -> torch.Tensor:
    """rewards [N, G] (one row per task) -> advantages [N, G].  A zero-variance group gives A = 0 everywhere.
    std_normalise=False is the Dr. GRPO variant (mean-centred only)."""
    centred = rewards - rewards.mean(dim=-1, keepdim=True)
    if not std_normalise:
        return centred
    return centred / (rewards.std(dim=-1, keepdim=True, unbiased=False) + eps)


# ------------------------------------------------------------------------------------------------------------------
# B1: DPO
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class DPOOut:
    loss: torch.Tensor          # scalar (mean over pairs)
    margin: torch.Tensor        # mean implicit reward margin  beta * (chosen log-ratio - rejected log-ratio)
    accuracy: torch.Tensor      # fraction of pairs with a positive margin
    chosen_reward: torch.Tensor
    rejected_reward: torch.Tensor


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float = 0.1) -> DPOOut:
    """All inputs are sequence log-probabilities [P] (summed over completion tokens).  ref_* carry no gradient."""
    chosen_lr = policy_chosen - ref_chosen.detach()
    rejected_lr = policy_rejected - ref_rejected.detach()
    logits = beta * (chosen_lr - rejected_lr)
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        return DPOOut(loss=loss, margin=logits.mean(), accuracy=(logits > 0).float().mean(),
                      chosen_reward=(beta * chosen_lr).mean(), rejected_reward=(beta * rejected_lr).mean())


# ------------------------------------------------------------------------------------------------------------------
# B2: off-policy clipped policy gradient
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class PGOut:
    loss: torch.Tensor
    pg_loss: torch.Tensor
    kl: torch.Tensor            # mean k3 KL(pi_theta || pi_ref) per completion token
    clip_frac: torch.Tensor     # fraction of completion tokens where the clipped branch was taken
    mean_w: torch.Tensor        # mean importance weight w_t
    trunc_frac: torch.Tensor    # fraction of tokens with pi_old / mu > C (weight truncated)
    mean_ratio: torch.Tensor    # mean rho_t


def pg_loss(logp_theta: torch.Tensor, logp_old: torch.Tensor, logp_mu: torch.Tensor, logp_ref: torch.Tensor,
            advantages: torch.Tensor, mask: torch.Tensor, eps: float = 0.2, C: float = 2.0, beta: float = 0.02,
            naive: bool = False) -> PGOut:
    """
    logp_theta [B, T]  log pi_theta(y_t)      (requires grad)
    logp_old   [B, T]  log pi_old(y_t)        (bf16 teacher-forced on the GPU at the start of the round)
    logp_mu    [B, T]  log mu(y_t)            (behavior_logprobs stored by the CPU sampler)
    logp_ref   [B, T]  log pi_ref(y_t)        (adapter disabled)
    advantages [B]     A_i of each completion (group-normalised over its task's G completions)
    mask       [B, T]  1 on completion tokens
    """
    mask = mask.to(logp_theta.dtype)
    n_tok = mask.sum().clamp_min(1.0)
    logp_old, logp_mu, logp_ref = logp_old.detach(), logp_mu.detach(), logp_ref.detach()
    A = advantages.detach().unsqueeze(-1).to(logp_theta.dtype)

    if naive:
        anchor = logp_mu                                   # pi_old := mu
        w = torch.ones_like(logp_theta)
        trunc = torch.zeros_like(logp_theta)
    else:
        anchor = logp_old
        raw = torch.exp(logp_old - logp_mu)                # pi_old / mu
        w = torch.clamp(raw, max=C)                        # truncated, no gradient (all inputs detached)
        trunc = (raw > C).to(logp_theta.dtype)

    rho = torch.exp(logp_theta - anchor)
    unclipped = rho * A
    clipped = torch.clamp(rho, 1.0 - eps, 1.0 + eps) * A
    surrogate = torch.minimum(unclipped, clipped)
    pg = -(w * surrogate * mask).sum() / n_tok

    d = logp_ref - logp_theta
    k3 = torch.exp(d) - d - 1.0
    kl = (k3 * mask).sum() / n_tok
    loss = pg + beta * kl

    with torch.no_grad():
        took_clip = (clipped < unclipped).to(logp_theta.dtype)
        return PGOut(loss=loss, pg_loss=pg.detach(), kl=kl.detach(),
                     clip_frac=(took_clip * mask).sum() / n_tok, mean_w=(w * mask).sum() / n_tok,
                     trunc_frac=(trunc * mask).sum() / n_tok, mean_ratio=(rho * mask).sum() / n_tok)


# ------------------------------------------------------------------------------------------------------------------
# A2 (b): the attention mask that reproduces the pruned sampler in PyTorch
# ------------------------------------------------------------------------------------------------------------------
def pruned_attention_mask(seq_len: int, shared_prefix: int, evicted_spans, pad_from: int | None = None,
                          dtype=torch.float32, device=None) -> torch.Tensor:
    """4D additive mask [1, 1, T, T] for one sequence (prompt + completion) sampled with structure-aware pruning.

    The CPU sampler filled the shared prefix [0, shared_prefix) with ordinary causal attention (nothing evicted),
    then hid the evicted table spans from every LATER token (task tokens and completion).  Positions were not
    renumbered.  So: query q < shared_prefix attends causally to everything; query q >= shared_prefix attends
    causally to everything except keys inside an evicted span.  pad_from: keys at or after it are padding.
    """
    allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
    for s, e in evicted_spans:
        allowed[shared_prefix:, s:e] = False
    if pad_from is not None:
        allowed[:, pad_from:] = False
        allowed[pad_from:, :] = False
        idx = torch.arange(pad_from, seq_len, device=device)
        allowed[idx, idx] = True            # padded rows attend to themselves only, so softmax stays finite
    mask = torch.zeros(seq_len, seq_len, dtype=dtype, device=device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]
