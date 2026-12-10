"""Day-1 checks of the brief: the HF checkpoint loads in PyTorch, the GGUF we built runs in llama.cpp,
and the chat template and tokenisation are the same in both.

    python scripts/day1_check.py            -> results/day1_check.json

1. chat template: the jinja template stored in our GGUF == the HF tokenizer's chat_template.
2. tokenisation: for all 252 task prompts (full schema) and their pruned A2 variants, llama.cpp's
   tokenizer applied to the HF-rendered prompt TEXT gives exactly the HF token ids.  (The sampler
   is fed the HF ids anyway; this shows the two stacks agree, so either side could render.)
3. the date line: the template inserts strftime_now() unless date_string is given; we pin it.
4. HF loads + GGUF runs: greedy continuation of one prompt in both (bf16 HF on CPU vs Q4_K_M) --
   the first tokens should agree; quantisation makes later divergence possible.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths, prompts  # noqa: E402
import sqlkit  # noqa: E402


def main() -> None:
    res = {}
    tok = prompts.get_tokenizer()
    tasks = sqlkit.load_tasks()

    # 1-2) template + tokenisation through llama.cpp
    with tempfile.TemporaryDirectory() as td:
        jobs = Path(td) / "tok.jsonl"
        texts = {}
        for t in tasks:
            texts[t["task_id"]] = prompts.chat_text(prompts.render_messages(t), tok)
            pruned = prompts.render_messages(t, prompts.link_tables(t["question"]))
            texts[t["task_id"] + "#pruned"] = prompts.chat_text(pruned, tok)
        jobs.write_text("".join(json.dumps({"id": k, "text": v}) + "\n" for k, v in texts.items()))
        out = Path(td) / "out.jsonl"
        subprocess.run([str(paths.SAMPLER), "-m", str(paths.GGUF_Q4), "--jobs", str(jobs), "--out", str(out),
                        "--mode", "tokenize", "-t", "4"], check=True, stderr=subprocess.DEVNULL)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
    gguf_template = next(r for r in rows if r["id"] == "__chat_template__")["chat_template"]
    res["chat_template_identical"] = gguf_template == tok.chat_template
    mism = []
    for r in rows:
        if r["id"] == "__chat_template__":
            continue
        k = r["id"]
        t = next(x for x in tasks if x["task_id"] == k.split("#")[0])
        msgs = prompts.render_messages(t, prompts.link_tables(t["question"]) if k.endswith("#pruned") else None)
        if r["ids"] != prompts.chat_ids(msgs, tok):
            mism.append(k)
    res["tokenization_prompts_checked"] = len(rows) - 1
    res["tokenization_mismatches"] = mism
    res["tokenization_identical"] = not mism

    # 3) date pinning
    m = sqlkit.render_prompt(tasks[0])
    unpinned = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    res["template_inserts_today_date"] = "Today Date: " + unpinned.split("Today Date: ")[1].split("\n")[0]
    res["pinned_date"] = paths.CHAT_DATE

    # 4) HF loads + GGUF runs: greedy continuation of the first task's prompt
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(paths.HF_DIR), dtype=torch.bfloat16)
    ids = prompts.chat_ids(m, tok)
    with torch.no_grad():
        gen = model.generate(torch.tensor([ids]), max_new_tokens=48, do_sample=False)[0, len(ids):].tolist()
    with tempfile.TemporaryDirectory() as td:
        j = Path(td) / "g.jsonl"
        j.write_text(json.dumps({"id": "x", "prompt_ids": ids}) + "\n")
        o = Path(td) / "o.jsonl"
        subprocess.run([str(paths.SAMPLER), "-m", str(paths.GGUF_Q4), "--jobs", str(j), "--out", str(o), "--mode",
                        "greedy", "--max-new", "48", "-t", "8", "--tasks-per-batch", "1"], check=True,
                       stderr=subprocess.DEVNULL)
        g2 = json.loads(o.read_text().splitlines()[0])["token_ids"][0]
    agree = 0
    for a, b in zip(gen, g2):
        if a != b:
            break
        agree += 1
    res["hf_loads"] = True
    res["gguf_runs"] = True
    res["hf_greedy"] = tok.decode(gen)
    res["gguf_greedy"] = tok.decode(g2)
    res["greedy_common_prefix_tokens"] = agree
    res["pass"] = res["chat_template_identical"] and res["tokenization_identical"]
    tag = os.environ.get("DAY1_TAG", "")              # e.g. "_3b" for the bonus Llama-3.2-3B checkpoint
    out = ROOT / "results" / f"day1_check{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("hf_greedy", "gguf_greedy")}, indent=2))
    print("HF  :", res["hf_greedy"][:200])
    print("GGUF:", res["gguf_greedy"][:200])


if __name__ == "__main__":
    main()
