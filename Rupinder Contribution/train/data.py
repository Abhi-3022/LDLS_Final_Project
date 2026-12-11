"""Rollout data -> padded training batches that reproduce exactly what the CPU sampler conditioned on.

Each sequence is  prompt tokens (prompt_token_ids from the prompts file, the same ids llama.cpp sampled with)
                + completion tokens (token_ids from the rollout row, end-of-turn token included when it stopped).
The attention mask is the A2 (b) pruning mask: tokens after the shared prefix do not see the evicted table spans.
Batches are LEFT-padded, so every completion ends at the last position and only the last K logits are needed.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from losses.losses import pruned_attention_mask  # noqa: E402

PAD_ID = 128004          # <|finetune_right_pad_id|>; never attended to


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompts(path) -> dict:
    return {r["task_id"]: r for r in read_jsonl(path)}


@dataclass
class Seq:
    task_id: str
    j: int                          # index of the completion inside its group
    prompt_ids: list
    comp_ids: list
    shared_prefix: int
    evict: list
    mu: list = field(default_factory=list)          # behaviour log-probs (CPU sampler)
    reward: float = 0.0
    old: list | None = None                         # pi_old log-probs (prepass)
    ref: list | None = None                         # pi_ref log-probs (prepass)


def rollout_groups(rollouts_path, prompts: dict, prepass_path=None, drop_zero_var=False, limit=None):
    """List of groups (one per task); each group is a list of G Seq."""
    pre = {}
    if prepass_path:
        pre = {r["task_id"]: r for r in read_jsonl(prepass_path)}
    groups = []
    for row in read_jsonl(rollouts_path):
        p = prompts[row["task_id"]]
        pids = p["prompt_token_ids"]
        if "prompt_tokens" in row and row["prompt_tokens"] != len(pids):
            raise ValueError(f"{row['task_id']}: prompt length differs from the one the sampler used")
        mode = row["sampler"]["mode"]
        evict = row.get("evicted_spans", []) if mode == "a1prune" else []
        L = row["sampler"].get("shared_prefix_tokens", 0) or len(pids)
        rewards = row.get("rewards") or [0.0] * len(row["token_ids"])
        g = []
        for j, ids in enumerate(row["token_ids"]):
            s = Seq(row["task_id"], j, pids, ids, L, evict, row["behavior_logprobs"][j], float(rewards[j]))
            if row["task_id"] in pre:
                s.old = pre[row["task_id"]]["old_logprobs"][j]
                s.ref = pre[row["task_id"]]["ref_logprobs"][j]
            g.append(s)
        k = sum(1 for s in g if s.reward > 0.5)
        if drop_zero_var and k in (0, len(g)):
            continue
        groups.append(g)
        if limit and len(groups) >= limit:
            break
    return groups


def make_batch(seqs, device, mask_dtype=torch.float32):
    """input_ids / position_ids [B, T], 4D additive mask [B, 1, T, T], and for the last K = max completion length
    positions: targets [B, K] and completion mask [B, K] (1 where the target is a completion token)."""
    lens = [len(s.prompt_ids) + len(s.comp_ids) for s in seqs]
    T, K = max(lens), max(len(s.comp_ids) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.long)
    neg = torch.finfo(mask_dtype).min
    mask = torch.full((B, 1, T, T), neg, dtype=mask_dtype)
    cmask = torch.zeros((B, K))
    for i, s in enumerate(seqs):
        n, o = lens[i], T - lens[i]
        ids[i, o:] = torch.tensor(s.prompt_ids + s.comp_ids)
        pos[i, o:] = torch.arange(n)
        mask[i, 0, o:, o:] = pruned_attention_mask(n, s.shared_prefix, s.evict, dtype=mask_dtype)[0, 0]
        idx = torch.arange(o)
        mask[i, 0, idx, idx] = 0.0                      # padding rows see themselves only
        cmask[i, K - len(s.comp_ids):] = 1.0
    targets = ids[:, T - K:]
    return {"input_ids": ids.to(device), "position_ids": pos.to(device), "attention_mask": mask.to(device),
            "targets": targets.to(device), "cmask": cmask.to(device), "K": K}


def per_token(seqs, field_name, K, device):
    """Right-aligned [B, K] tensor of a per-token list field (mu / old / ref), zeros where there is no token."""
    out = torch.zeros((len(seqs), K))
    for i, s in enumerate(seqs):
        v = getattr(s, field_name)
        out[i, K - len(v):] = torch.tensor(v, dtype=torch.float32)
    return out.to(device)
