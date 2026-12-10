"""Teacher-forced per-token log-probabilities of completions under a HF causal LM (plain or PEFT).

Used for pi_old / pi_ref (prepass, no grad), for pi_theta in the trainer (with grad), and by the
checks.  Only completion positions are pushed through the LM head, in fp32 and in chunks, so the
[tokens x 128k vocab] logits of the prompt are never materialised.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def split_model(model):
    """(decoder trunk, lm_head) of a causal LM, looking through PEFT / DDP wrappers."""
    m = model
    while hasattr(m, "module") and not hasattr(m, "lm_head"):      # DDP
        m = m.module
    if hasattr(m, "get_base_model"):                                # PEFT
        m = m.get_base_model()
    return m.model, m.lm_head


def pad_batch(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    return ids.to(device), att.to(device)


def completion_logprobs(model, prompts: list[list[int]], completions: list[list[int]], *, pad_id: int = 0,
                        head_chunk: int = 2048, autocast_dtype: torch.dtype | None = None,
                        return_entropy: bool = False):
    """log pi(y_t | x, y_<t) for every completion token, as a flat tensor plus per-sequence lengths.

    Sequences are right-padded into one batch.  Position p's logits predict token p+1, so the
    completion tokens of sequence i (positions P_i .. P_i+L_i-1) are scored by the hidden states at
    positions P_i-1 .. P_i+L_i-2.  The LM head runs in fp32 on those rows only.
    Returns (flat_logprobs [sum L_i], lengths [n]) and optionally the per-token entropy.
    """
    device = next(model.parameters()).device
    trunk, head = split_model(model)
    seqs = [p + c for p, c in zip(prompts, completions)]
    ids, att = pad_batch(seqs, pad_id, device)
    ctx = (torch.autocast(device_type=device.type, dtype=autocast_dtype)
           if autocast_dtype is not None else torch.autocast(device_type=device.type, enabled=False))
    with ctx:
        hidden = trunk(input_ids=ids, attention_mask=att).last_hidden_state          # [n, L, d]
    rows, cols, targets = [], [], []
    for i, (p, c) in enumerate(zip(prompts, completions)):
        P, Lc = len(p), len(c)
        rows.append(torch.full((Lc,), i, dtype=torch.long))
        cols.append(torch.arange(P - 1, P - 1 + Lc, dtype=torch.long))
        targets.append(torch.tensor(c, dtype=torch.long))
    rows, cols, targets = (torch.cat(x).to(device) for x in (rows, cols, targets))
    h = hidden[rows, cols]                                                            # [N, d]
    W = head.weight.float()                       # cast once per call (frozen; LoRA never targets the head)
    b = getattr(head, "bias", None)
    b = b.float() if b is not None else None
    out_lp, out_ent = [], []
    for s in range(0, h.shape[0], head_chunk):
        hs = h[s: s + head_chunk].float()
        logits = F.linear(hs, W, b)
        lsm = torch.log_softmax(logits, dim=-1)
        out_lp.append(lsm.gather(-1, targets[s: s + head_chunk, None]).squeeze(-1))
        if return_entropy:
            with torch.no_grad():
                out_ent.append(-(lsm.exp() * lsm).sum(-1))
    flat = torch.cat(out_lp) if out_lp else torch.zeros(0, device=device)
    lengths = torch.tensor([len(c) for c in completions], device=device)
    if return_entropy:
        return flat, lengths, (torch.cat(out_ent) if out_ent else torch.zeros(0, device=device))
    return flat, lengths


def sequence_sums(flat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Sum the flat per-token values back into one value per sequence."""
    idx = torch.repeat_interleave(torch.arange(len(lengths), device=flat.device), lengths)
    return torch.zeros(len(lengths), device=flat.device, dtype=flat.dtype).index_add(0, idx, flat)
