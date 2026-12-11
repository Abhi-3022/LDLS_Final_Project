"""Compare two prepass files token by token (e.g. the Bhaskera-built NF4 model vs the plain-stack NF4 model).

    python tests/compare_prepass.py A.jsonl B.jsonl
"""
import json
import sys

import numpy as np

a = {r["task_id"]: r for r in map(json.loads, open(sys.argv[1], encoding="utf-8"))}
b = {r["task_id"]: r for r in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
d = []
for t in a:
    for x, y in zip(a[t]["old_logprobs"], b[t]["old_logprobs"]):
        d.extend(abs(u - v) for u, v in zip(x, y))
d = np.array(d)
print(f"{len(a)} tasks, {len(d)} tokens: max |diff| {d.max():.3e}, mean |diff| {d.mean():.3e}, "
      f"tokens with |diff| > 0.05: {(d > 0.05).mean():.4%}")
