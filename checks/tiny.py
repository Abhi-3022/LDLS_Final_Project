"""A tiny random Llama (+ the cached Llama tokenizer) for the CPU checks C3/C4 and trainer smoke tests."""

from __future__ import annotations

import os
from pathlib import Path

import torch

TOKENIZER = os.environ.get("TINY_TOKENIZER", "hf-internal-testing/llama-tokenizer")


def tiny_llama(seed: int = 0, vocab_size: int = 32000):
    """vocab_size=128256 gives a tiny model that accepts real Llama-3 token ids (trainer smoke tests)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=True, attn_implementation="eager")
    m = LlamaForCausalLM(cfg).float().eval()
    return m


def tiny_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def save_tiny(dirpath: Path, seed: int = 0, vocab_size: int = 128256) -> Path:
    """Write a tiny model + tokenizer as a HF directory (used to smoke-test the Bhaskera trainer on CPU)."""
    dirpath = Path(dirpath)
    if (dirpath / "config.json").exists():
        return dirpath
    m = tiny_llama(seed, vocab_size=vocab_size)
    m.save_pretrained(dirpath)
    tiny_tokenizer().save_pretrained(dirpath)
    return dirpath
