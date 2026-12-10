"""C5. Round trip (after GPU round 1): the adapter converted to GGUF gives near-identical greedy outputs
on 20 prompts to the HF model with the adapter merged.  Reports the agreement rate and the
perplexity of each on a fixed sample.

    python checks/c5_round_trip.py --run runs/r1_b2

Path used: convert_lora_to_gguf.py (PEFT adapter -> GGUF LoRA, f16) loaded with --lora on our
Q4_K_M base.  (Llama's adapter converts; the merge -> convert_hf_to_gguf -> quantize fallback is
`--merge-path`, also reported when asked.)

Compared:
  HF   : base + runs/<run>/adapter merged in fp32 on CPU (not the bf16 hf_merged export, see below), greedy, 128 new tokens
  GGUF : Q4_K_M base + adapter.gguf in rl-sampler --mode greedy, 128 new tokens
  base : the same two for the base model (HF fp32 vs Q4_K_M) -- the quantisation gap alone, as a yardstick
  F16  : the same adapter.gguf on the F16 GGUF vs HF merged in fp32 -- the conversion alone (no quantisation)
Fixed sample for perplexity: the first correct completion of each of the first 40 round-0 tasks that
have one (teacher-forced), scored under HF (merged) and GGUF (+LoRA) and, for reference, both bases.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rl import paths, prompts, rollouts  # noqa: E402
from rl.logprobs import completion_logprobs  # noqa: E402
import sqlkit  # noqa: E402

N_PROMPTS, MAX_NEW, N_PPL = 20, 128, 40


def convert_adapter(run: Path) -> Path:
    out = run / "adapter.gguf"
    if not out.exists():
        subprocess.run([sys.executable, str(paths.LLAMA_CPP / "convert_lora_to_gguf.py"), str(run / "adapter"),
                        "--base", str(paths.HF_DIR), "--outtype", "f16", "--outfile", str(out)], check=True)
    return out


def merge_path(run: Path) -> Path:
    """Fallback path: merged HF -> F16 GGUF -> Q4_K_M.  Caveat: hf_merged is Bhaskera's bf16 export, which
    rounds away most of a small LoRA update (see main); this path is only a fallback and is not used for Llama."""
    f16, q4 = run / "merged-F16.gguf", run / "merged-Q4_K_M.gguf"
    if not q4.exists():
        subprocess.run([sys.executable, str(paths.LLAMA_CPP / "convert_hf_to_gguf.py"), str(run / "hf_merged"),
                        "--outtype", "f16", "--outfile", str(f16)], check=True)
        subprocess.run([str(paths.BIN / "llama-quantize"), str(f16), str(q4), "Q4_K_M"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return q4


def hf_greedy(model, ids_list):
    outs = []
    for ids in ids_list:
        with torch.no_grad():
            g = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                               max_new_tokens=MAX_NEW, do_sample=False)[0, len(ids):].tolist()
        outs.append(g)
    return outs


def gguf_greedy(model: Path, lora: Path | None, ids_list, work: Path, tag: str):
    jobs = [{"id": f"p{i}", "prompt_ids": ids} for i, ids in enumerate(ids_list)]
    r = rollouts.run_sampler(jobs, work, mode="greedy", G=1, max_new=MAX_NEW, threads=16, tasks_per_batch=4,
                             model=model, lora=lora, tag=tag)
    got = {x["id"]: x["token_ids"][0] for x in rollouts.read_jsonl(r["out"])}
    return [got[f"p{i}"] for i in range(len(ids_list))]


def strip_eot(t, eot):
    return t[:-1] if t and t[-1] in eot else t


def agreement(a, b, eot):
    exact = sum(strip_eot(x, eot)[:MAX_NEW] == strip_eot(y, eot)[:MAX_NEW] for x, y in zip(a, b))
    pref = []
    for x, y in zip(a, b):
        k = 0
        while k < min(len(x), len(y)) and x[k] == y[k]:
            k += 1
        pref.append(k / max(1, min(len(x), len(y))))
    return {"exact_match_rate": exact / len(a), "mean_common_prefix_frac": sum(pref) / len(pref)}


def ppl_hf(model, sample):
    lp, _ = completion_logprobs(model, [s[0] for s in sample], [s[1] for s in sample])
    return math.exp(-float(lp.mean()))


def ppl_gguf(model: Path, lora: Path | None, sample, work: Path, tag: str):
    jobs = [{"id": f"s{i}", "prompt_ids": p, "token_ids": c} for i, (p, c) in enumerate(sample)]
    extra = ["--lora", str(lora)] if lora else []
    r = rollouts.run_sampler(jobs, work, mode="rescore", threads=16, model=model, tag=tag, extra_args=extra)
    lps = [x for row in rollouts.read_jsonl(r["out"]) for x in row["logprobs"]]
    return math.exp(-sum(lps) / len(lps))


def main() -> None:
    from transformers import AutoModelForCausalLM
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--merge-path", action="store_true", help="also evaluate merged->GGUF->Q4_K_M")
    a = ap.parse_args()
    run = ROOT / a.run
    work = run / "c5"
    tok = prompts.get_tokenizer()
    eot = {tok.convert_tokens_to_ids("<|eot_id|>"), tok.eos_token_id}
    tasks = [t for t in sqlkit.load_tasks() if t["split"] == "heldout"][:N_PROMPTS]
    ids_list = [prompts.chat_ids(sqlkit.render_prompt(t), tok) for t in tasks]
    r0 = rollouts.read_jsonl(ROOT / "runs" / "round0" / "rollouts.jsonl")
    sample = [(r["prompt_ids"], r["token_ids"][r["rewards"].index(1.0)]) for r in r0 if 1.0 in r["rewards"]][:N_PPL]

    lora = convert_adapter(run)
    res = {"check": "C5 round trip", "run": a.run, "path": "convert_lora_to_gguf.py + --lora on Q4_K_M base",
           "n_prompts": len(ids_list), "max_new_tokens": MAX_NEW, "ppl_sample_completions": len(sample)}

    # The HF side is base + PEFT adapter merged in fp32.  NOT the bf16 `hf_merged` export: the LoRA update is
    # ~1e-5 per weight, below bf16 resolution of the base weights, so a bf16 merge rounds most of it away
    # (measured on r1_b2, layer-5 q_proj: relative error 0.85 of dW).  The trained policy is base + unrounded dW.
    torch.set_num_threads(32)
    base = AutoModelForCausalLM.from_pretrained(str(paths.HF_DIR), dtype=torch.float32).eval()
    b_hf = hf_greedy(base, ids_list)
    b_gg = gguf_greedy(paths.GGUF_Q4, None, ids_list, work, "greedy_base")
    res["base_reference"] = {**agreement(b_hf, b_gg, eot), "ppl_hf": ppl_hf(base, sample),
                             "ppl_gguf": ppl_gguf(paths.GGUF_Q4, None, sample, work, "ppl_base")}
    # conversion yardstick without an adapter: F16 GGUF vs HF fp32 (expected 100%)
    res["base_f16_reference"] = agreement(b_hf, gguf_greedy(paths.GGUF_F16, None, ids_list, work, "greedy_base_f16"), eot)
    del base
    from peft import PeftModel
    hf = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(str(paths.HF_DIR), dtype=torch.float32),
                                   str(run / "adapter")).merge_and_unload().eval()
    g_hf = hf_greedy(hf, ids_list)
    # 1) the C5 claim, conversion only: the SAME adapter.gguf on the F16 GGUF of the same checkpoint
    g_f16 = gguf_greedy(paths.GGUF_F16, lora, ids_list, work, "greedy_lora_f16")
    res["conversion_f16"] = {**agreement(g_hf, g_f16, eot), "ppl_hf_merged_fp32": ppl_hf(hf, sample),
                             "ppl_gguf_f16_lora": ppl_gguf(paths.GGUF_F16, lora, sample, work, "ppl_lora_f16")}
    # 2) what the sampler actually runs: adapter.gguf on the Q4_K_M base (conversion + quantisation gap)
    g_gg = gguf_greedy(paths.GGUF_Q4, lora, ids_list, work, "greedy_lora")
    res["trained"] = {**agreement(g_hf, g_gg, eot), "ppl_hf_merged": res["conversion_f16"]["ppl_hf_merged_fp32"],
                      "ppl_gguf_lora": ppl_gguf(paths.GGUF_Q4, lora, sample, work, "ppl_lora")}
    del hf
    res["adapter_changes_outputs"] = agreement(b_gg, g_gg, eot)
    if a.merge_path:
        q4 = merge_path(run)
        g_m = gguf_greedy(q4, None, ids_list, work, "greedy_merged_q4")
        res["merge_path"] = {**agreement(g_hf, g_m, eot), "ppl": ppl_gguf(q4, None, sample, work, "ppl_merged")}
    res["examples"] = [{"task": t["task_id"], "hf": tok.decode(x, skip_special_tokens=True)[:300],
                        "gguf": tok.decode(y, skip_special_tokens=True)[:300]} for t, x, y in zip(tasks[:3], g_hf, g_gg)]
    dst = ROOT / "results" / "checks" / f"c5_{run.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=2))
    t, b = res["trained"], res["base_reference"]
    print(f"C5 {a.run}: greedy exact match {100 * t['exact_match_rate']:.0f}% (base HF vs Q4: {100 * b['exact_match_rate']:.0f}%), "
          f"common prefix {100 * t['mean_common_prefix_frac']:.0f}%; ppl HF-merged {t['ppl_hf_merged']:.3f} vs "
          f"GGUF+LoRA {t['ppl_gguf_lora']:.3f} (base: {b['ppl_hf']:.3f} vs {b['ppl_gguf']:.3f})")
    c = res["conversion_f16"]
    print(f"   conversion only (F16 GGUF + LoRA vs HF merged fp32): exact match {100 * c['exact_match_rate']:.0f}%, "
          f"common prefix {100 * c['mean_common_prefix_frac']:.0f}%, ppl {c['ppl_hf_merged_fp32']:.3f} vs {c['ppl_gguf_f16_lora']:.3f}")


if __name__ == "__main__":
    main()
