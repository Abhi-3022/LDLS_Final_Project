"""Training data from rollout files: G-completion groups (B2) and verifier-mined pairs (DPO).

Every completion is addressed by a key "<tag>|<task_id>|<g>" where <tag> names the rollout file
(e.g. r0, r1), so stale round-0 and fresh round-1 data can be mixed in round 2 and their
prepass log-probabilities looked up unambiguously.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def key(tag: str, task_id: str, g: int) -> str:
    return f"{tag}|{task_id}|{g}"


@dataclass
class Group:
    tag: str
    task_id: str
    prompt_ids: list
    token_ids: list            # G lists
    mu_lp: list                # G lists (behavior_logprobs)
    rewards: list              # G floats
    keys: list = field(default_factory=list)

    @property
    def zero_variance(self) -> bool:
        return max(self.rewards) == min(self.rewards)


def load_groups(spec: list[dict]) -> list[Group]:
    """spec: [{"path": rollouts.jsonl, "tag": "r0"}, ...]"""
    out = []
    for s in spec:
        for r in read_jsonl(s["path"]):
            G = len(r["token_ids"])
            out.append(Group(tag=s["tag"], task_id=r["task_id"], prompt_ids=r["prompt_ids"], token_ids=r["token_ids"],
                             mu_lp=r["behavior_logprobs"], rewards=[float(x) for x in r["rewards"]],
                             keys=[key(s["tag"], r["task_id"], g) for g in range(G)]))
    return out


# ------------------------------------------------------------------------------------------------
# DPO pairs: the selection rule of lab/tools/mine_pairs.py, applied to completion INDICES so the
# trainer uses the sampled token ids (re-tokenising text could change them).
# ------------------------------------------------------------------------------------------------


def mine_pairs(rows: list[dict], tag: str, pairs_per_task: int = 2, max_len_ratio: float = 1.5) -> tuple[list, dict]:
    """Length-matched (chosen = correct, rejected = wrong) pairs per task, identical to mine_pairs.py.

    mine_pairs.py de-duplicates completion strings, sorts by character length, takes the
    `pairs_per_task` shortest correct ones and pairs each with the unused wrong one closest in
    length, dropping pairs whose lengths differ by more than `max_len_ratio`.
    """
    pairs, stats = [], {"tasks": len(rows), "no_contrast": 0, "dropped_len": 0}
    for r in rows:
        texts, rew = r["completions"], r["rewards"]
        first = {}
        for i, t in enumerate(texts):
            first.setdefault(t, i)                                  # de-duplicate (set() in mine_pairs.py)
        good = sorted({t for t, s in zip(texts, rew) if s > 0}, key=len)
        bad = sorted({t for t, s in zip(texts, rew) if s <= 0}, key=len)
        if not good or not bad:
            stats["no_contrast"] += 1
            continue
        unused = list(bad)
        for c in good[:pairs_per_task]:
            if not unused:
                break
            w = min(unused, key=lambda x: abs(len(x) - len(c)))
            if max(len(c), len(w)) > max_len_ratio * max(1, min(len(c), len(w))):
                stats["dropped_len"] += 1
                continue
            unused.remove(w)
            gc, gr = first[c], first[w]
            pairs.append({"tag": tag, "task_id": r["task_id"], "chosen_g": gc, "rejected_g": gr,
                          "prompt_ids": r["prompt_ids"], "chosen_ids": r["token_ids"][gc],
                          "rejected_ids": r["token_ids"][gr],
                          "chosen_key": key(tag, r["task_id"], gc), "rejected_key": key(tag, r["task_id"], gr),
                          "chosen_chars": len(c), "rejected_chars": len(w)})
    stats["pairs"] = len(pairs)
    stats["completions_used"] = len({p["chosen_key"] for p in pairs} | {p["rejected_key"] for p in pairs})
    return pairs, stats


def batches(items: list, size: int, seed: int, epoch: int) -> list[list]:
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    return [[items[i] for i in idx[s: s + size]] for s in range(0, len(idx), size)]
