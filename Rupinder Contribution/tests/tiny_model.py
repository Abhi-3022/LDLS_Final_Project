"""A tiny randomly initialised Llama (same architecture family and tokenizer as Llama-3.2-1B) for CPU checks."""
from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM


def tiny_llama(vocab_size: int = 128256, seed: int = 0, attn: str = "eager") -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      rope_theta=500000.0, tie_word_embeddings=True,
                      bos_token_id=min(128000, vocab_size - 2), eos_token_id=min(128009, vocab_size - 1),
                      pad_token_id=min(128009, vocab_size - 1))
    cfg._attn_implementation = attn
    m = LlamaForCausalLM(cfg)
    m.eval()
    return m
