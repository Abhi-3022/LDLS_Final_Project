"""Render a task into the chat text the policy sees.  Shared by the sampler, the trainer and the evaluation,
so the prompt the CPU sampled from and the prompt the GPU conditions on are the same string.

The Llama 3.2 chat template writes "Today Date: <today>" into the system block.  That would change the shared
prefix every day (and between the CPU sampler and a later GPU job), so the date is frozen here.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB_ENV = ROOT / "lab" / "env"
if str(LAB_ENV) not in sys.path:
    sys.path.insert(0, str(LAB_ENV))

from sqlkit import render_prompt  # noqa: E402  (Lec27: system prompt + schema + question)
from fewshot import fewshot_block  # noqa: E402

DATE_STRING = "26 Jul 2024"      # the template's own default; frozen so the prompt never depends on today's date
DEFAULT_TOKENIZER = ROOT / "models" / "Llama-3.2-1B-Instruct"


def load_tokenizer(path=DEFAULT_TOKENIZER):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def render_messages(task: dict, fewshot: bool = False) -> list:
    msgs = render_prompt(task)
    if fewshot:                                  # few-shot block appended to the system message (shared prefix)
        msgs = [dict(msgs[0], content=msgs[0]["content"] + "\n\n" + fewshot_block())] + msgs[1:]
    return msgs


def render_prompt_text(task: dict, tokenizer, fewshot: bool = False) -> str:
    """Chat text up to and including the assistant header (add_generation_prompt)."""
    return tokenizer.apply_chat_template(
        render_messages(task, fewshot), tokenize=False, add_generation_prompt=True, date_string=DATE_STRING)
