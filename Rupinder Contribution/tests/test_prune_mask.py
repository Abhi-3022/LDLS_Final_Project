"""A2 (b) in PyTorch: the 4D attention mask must reproduce what the pruned CPU sampler computed.

Reference (what llama.cpp does): prefill the shared prefix with ordinary causal attention into a KV cache, delete
the evicted span's entries from the cache (positions are NOT renumbered), then run the task + completion tokens on
top of that cache at their original positions.  Our trainer instead runs ONE forward over the whole sequence with
losses.pruned_attention_mask.  The two must give the same logits for every token after the shared prefix.

    python tests/test_prune_mask.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from losses.losses import pruned_attention_mask  # noqa: E402
from tiny_model import tiny_llama  # noqa: E402


def cache_reference(model, ids, L, spans):
    from transformers import DynamicCache
    T = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids[:, :L], position_ids=torch.arange(L)[None], past_key_values=cache, use_cache=True)
    keep = torch.ones(L, dtype=torch.bool)
    for s, e in spans:
        keep[s:e] = False
    for layer in cache.layers:                       # evict: drop those positions' K and V in every layer
        layer.keys = layer.keys[:, :, keep]
        layer.values = layer.values[:, :, keep]
    kv_len = int(keep.sum())
    with torch.no_grad():
        out = model(input_ids=ids[:, L:], position_ids=torch.arange(L, T)[None], past_key_values=cache,
                    attention_mask=torch.ones(1, kv_len + T - L, dtype=torch.long), use_cache=True)
    return out.logits[0]


def main() -> int:
    model = tiny_llama(vocab_size=1000, seed=3)
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for T, L, spans in [(24, 14, [[3, 7]]), (30, 18, [[2, 5], [9, 13]]), (20, 12, [])]:
        ids = torch.randint(0, 1000, (1, T), generator=g)
        ref = cache_reference(model, ids, L, spans)
        mask = pruned_attention_mask(T, L, spans)
        with torch.no_grad():
            got = model(input_ids=ids, attention_mask=mask, position_ids=torch.arange(T)[None]).logits[0, L:]
            plain = model(input_ids=ids).logits[0, L:]
        d = (got - ref).abs().max().item()
        d_plain = (plain - ref).abs().max().item()
        worst = max(worst, d)
        print(f"T={T} L={L} evicted={spans}:  mask vs evicted-cache max |diff| = {d:.2e}"
              f"   (unpruned forward vs evicted-cache: {d_plain:.2e})")
    ok = worst < 1e-5
    print("prune-mask check", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def test_prune_mask():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
