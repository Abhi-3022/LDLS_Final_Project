"""Building the policy and teacher-forced token log-probabilities.

stack="bhaskera" (default): the model is built by the Bhaskera Stack (bhaskera.models.loader.build_model, configured
    by configs/bhaskera_policy.yaml): HF load, introspection, QLoRA NF4, PEFT LoRA on attention + MLP.
stack="plain": the earlier direct transformers + bitsandbytes + PEFT path (kept for the equivalence check).
Either way the result is a PEFT model; DPO / B2 (losses/losses.py) and the training loops are our own.
"""
from __future__ import annotations

import csv
import datetime as dt
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# LoRA on attention and MLP (the brief, dense family).  "attn" = attention projections only (analysis Q4 ablation).
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_TARGET_SETS = {"all": LORA_TARGETS, "attn": ["q_proj", "k_proj", "v_proj", "o_proj"]}


def pick_device(dry_run: bool):
    if not dry_run and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_base(model_path: str, quant: str, attn: str, device, dry_run: bool):
    """quant: nf4 (QLoRA), bf16, or none (fp32, CPU dry run)."""
    if dry_run:
        from tiny_model import tiny_llama
        return tiny_llama(vocab_size=128256, attn=attn).to(device)
    from transformers import AutoModelForCausalLM
    kw = {"attn_implementation": attn}
    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kw["dtype"] = torch.bfloat16
        kw["device_map"] = {"": device.index or 0}
    elif quant == "bf16":
        kw["dtype"] = torch.bfloat16
    else:
        kw["dtype"] = torch.float32
    m = AutoModelForCausalLM.from_pretrained(model_path, **kw)
    if quant != "nf4":
        m = m.to(device)
    m.config.use_cache = False
    return m


def add_lora(model, r=16, alpha=32, init_adapter=None, trainable=True, targets=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=trainable)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(targets or LORA_TARGETS), bias="none",
                     task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


BHASKERA_YAML = ROOT / "configs" / "bhaskera_policy.yaml"


def _dry_run_model_dir(attn: str) -> str:
    """The tiny random Llama of the CPU smoke tests, saved once so Bhaskera can load it by path."""
    import tempfile
    d = Path(tempfile.gettempdir()) / f"final_project_tiny_llama_{attn}"
    if not (d / "config.json").exists():
        from tiny_model import tiny_llama
        tiny_llama(vocab_size=128256, attn=attn).save_pretrained(str(d))
    return str(d)


def bhaskera_config(model_path, quant, attn, lora, r, alpha, targets=None):
    import yaml
    from bhaskera.config import Config
    raw = yaml.safe_load(open(BHASKERA_YAML, encoding="utf-8"))
    raw["model"].update(name=str(model_path), attn_impl=attn,
                        dtype={"nf4": "bfloat16", "bf16": "bfloat16"}.get(quant, "float32"),
                        quantization="qlora" if quant == "nf4" else "none")
    raw["lora"].update(enabled=bool(lora), r=int(r), alpha=int(alpha))
    if targets:
        raw["lora"]["target_modules"] = list(targets)
    return Config.from_dict(raw)


def _load_adapter_weights(model, adapter_dir):
    """Load a saved PEFT adapter into the LoRA modules Bhaskera created (same r / alpha / targets required)."""
    import json
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    acfg = json.load(open(Path(adapter_dir) / "adapter_config.json", encoding="utf-8"))
    pc = model.peft_config["default"]
    if acfg["r"] != pc.r or acfg["lora_alpha"] != pc.lora_alpha or set(acfg["target_modules"]) != set(pc.target_modules):
        raise ValueError(f"adapter {adapter_dir} does not match the Bhaskera LoRA config (r / alpha / targets)")
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    if res.unexpected_keys:
        raise ValueError(f"adapter keys not used: {res.unexpected_keys[:5]}")
    n_lora = sum(1 for k in model.state_dict() if "lora_" in k)
    if n_lora != len(sd):
        raise ValueError(f"adapter has {len(sd)} tensors, model has {n_lora} LoRA tensors")


def build_policy(model_path, quant, attn, device, dry_run, lora=True, r=16, alpha=32, init_adapter=None,
                 trainable=True, stack="bhaskera", targets=None):
    """quant: nf4 (QLoRA), bf16, or none (fp32; CPU dry run).  lora=False gives the bare base model."""
    if dry_run:
        quant = "none"
    if stack == "plain":
        base = load_base(model_path, quant, attn, device, dry_run)
        if not lora:
            return base
        return add_lora(base, r, alpha, init_adapter=init_adapter, trainable=trainable, targets=targets)
    from bhaskera.models.loader import build_model
    path = _dry_run_model_dir(attn) if dry_run else model_path
    model, profile = build_model(bhaskera_config(path, quant, attn, lora, r, alpha, targets), device)
    model.config.use_cache = False
    if lora and init_adapter:
        _load_adapter_weights(model, init_adapter)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def token_logprobs(model, batch, temperature: float = 1.0):
    """log softmax(logits / T)[y_t] for the last K positions' targets: [B, K] float32 (0 where cmask is 0)."""
    K = batch["K"]
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"], logits_to_keep=K + 1, use_cache=False)
    logits = out.logits[:, :-1].float() / temperature          # positions T-1-K .. T-2 predict the last K tokens
    lp = logits.gather(-1, batch["targets"].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    return lp * batch["cmask"]


class Budget:
    """Wall-clock minutes of this job; appends a row to gpu_budget.csv (also when the job fails)."""

    def __init__(self, path, purpose):
        self.path, self.purpose, self.t0 = path, purpose, time.time()
        import signal
        # SLURM sends SIGTERM at the time limit: turn it into an exception so the job is logged as failed
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit("SIGTERM (time limit?)")))

    def minutes(self):
        return (time.time() - self.t0) / 60.0

    def log(self, outcome):
        if not self.path:
            return
        new = not Path(self.path).exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "purpose", "minutes", "outcome"])
            w.writerow([dt.date.today().isoformat(), self.purpose, f"{self.minutes():.1f}", outcome])
