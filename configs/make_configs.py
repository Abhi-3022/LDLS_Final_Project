"""Generate every training config from one table (run once; the YAMLs are committed).

    python configs/make_configs.py

Each YAML is a Bhaskera config (model / lora / training / checkpoint) plus an `rl:` section read by
rl/train.py.  Round-2 configs read the round-1 policy that sampled round 1 from $R1_BEST (r1_dpo or
r1_b2); round-3 configs (bonus) read the round-2 policy from $R2_BEST (r2_dpo or r2_b2).
Bonus configs: r1_kto (KTO vs DPO on round 0), r3_* (third round), 3b_r1_* (Llama-3.2-3B + QLoRA).
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

BASE = {
    "model": {"name": "models/hf/Llama-3.2-1B-Instruct", "dtype": "bfloat16", "attn_impl": "sdpa",
              "quantization": "none", "fused_linear_ce": False, "use_liger_kernel": False},
    # dense family: LoRA on every attention + MLP projection (the brief's "attention + MLP projections")
    "lora": {"enabled": True, "r": 16, "alpha": 32, "dropout": 0.0,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    "training": {"lr": 2.0e-5, "weight_decay": 0.0, "warmup_steps": 2, "grad_clip": 1.0, "max_grad_norm": 1.0,
                 "seed": 42, "distributed": {"strategy": "ddp"}, "optimizer": {"backend": "default"}},
    "checkpoint": {"enabled": False},
    "logging": {"tracker": None},
}

PG = {"clip_eps": 0.2, "trunc_c": 2.0, "kl_beta": 0.02, "epochs": 2, "tasks_per_step": 4, "std_normalize": True,
      "time_limit_min": 34, "export_merged": True}
DPO = {"dpo_beta": 0.1, "epochs": 2, "pairs_per_step": 16, "pairs_per_micro": 4, "time_limit_min": 34,
       "export_merged": True}

R0 = {"path": "runs/round0/rollouts.jsonl", "tag": "r0"}
R1 = {"path": "runs/round1/rollouts.jsonl", "tag": "r1"}
R2 = {"path": "runs/round2/rollouts.jsonl", "tag": "r2"}
KTO = {"kto_beta": 0.1, "epochs": 2, "completions_per_step": 32, "completions_per_micro": 8, "time_limit_min": 34,
       "export_merged": True}
# bonus: Llama-3.2-3B-Instruct with QLoRA (NF4 base, bf16 compute; LoRA targets found the same way)
M3B = {"name": "models/hf/Llama-3.2-3B-Instruct", "quantization": "qlora"}
R0_3B = {"path": "runs/3b/round0/rollouts.jsonl", "tag": "r0"}

RUNS = {
    # ---- round 1 (from the base model) ----
    "r1_prepass": {"rl": {"stage": "prepass", "rollouts": [R0], "out": "runs/round0/prepass_base.pt",
                          "time_limit_min": 34}},
    "r1_dpo": {"training": {"lr": 2.0e-5},
               "rl": {"stage": "dpo", "pairs": ["runs/round0/pairs.jsonl"], "logprobs": "runs/round0/prepass_base.pt",
                      "dpo_ref": "ref", "out_dir": "runs/r1_dpo", **DPO}},
    "r1_b2": {"training": {"lr": 3.0e-5},
              "rl": {"stage": "pg", "rollouts": [R0], "logprobs": "runs/round0/prepass_base.pt",
                     "out_dir": "runs/r1_b2", "naive": False, **PG}},
    "r1_naive": {"training": {"lr": 3.0e-5},
                 "rl": {"stage": "pg", "rollouts": [R0], "logprobs": "runs/round0/prepass_base.pt",
                        "out_dir": "runs/r1_naive", "naive": True, **PG}},
    # ---- round 2 (from the round-1 policy that sampled round 1: $R1_BEST) ----
    "r2_prepass": {"rl": {"stage": "prepass", "rollouts": [R0, R1], "init_adapter": "runs/${R1_BEST}/adapter",
                          "out": "runs/round1/prepass_r1.pt", "time_limit_min": 34}},
    "r2_dpo": {"training": {"lr": 2.0e-5},
               "rl": {"stage": "dpo", "pairs": ["runs/round1/pairs.jsonl"], "logprobs": "runs/round1/prepass_r1.pt",
                      # iterative DPO: the reference is the round-1 policy ("old"); "ref" = base (own ablation)
                      "dpo_ref": "old", "init_adapter": "runs/${R1_BEST}/adapter", "out_dir": "runs/r2_dpo", **DPO}},
    "r2_b2": {"training": {"lr": 3.0e-5},
              "rl": {"stage": "pg", "rollouts": [R1, R0], "logprobs": "runs/round1/prepass_r1.pt",
                     "init_adapter": "runs/${R1_BEST}/adapter", "out_dir": "runs/r2_b2", "naive": False, **PG}},
    # ---- own ablation (analysis Q5): round-2 DPO with the BASE model as reference instead of the round-1 policy ----
    "r2_dpo_refbase": {"training": {"lr": 2.0e-5},
                       "rl": {"stage": "dpo", "pairs": ["runs/round1/pairs.jsonl"], "logprobs": "runs/round1/prepass_r1.pt",
                              "dpo_ref": "ref", "init_adapter": "runs/${R1_BEST}/adapter",
                              "out_dir": "runs/r2_dpo_refbase", **DPO}},
    # ---- bonus: KTO on the same round-0 rollouts as r1_dpo (all 1696 completions, unpaired labels) ----
    "r1_kto": {"training": {"lr": 2.0e-5},
               "rl": {"stage": "kto", "rollouts": [R0], "logprobs": "runs/round0/prepass_base.pt", "kto_ref": "ref",
                      "out_dir": "runs/r1_kto", **KTO}},
    # follow-up: KTO without the zero-variance groups (does learning from all-wrong groups cause the T10 drop?)
    "r1_kto_nozv": {"training": {"lr": 2.0e-5},
                    "rl": {"stage": "kto", "rollouts": [R0], "logprobs": "runs/round0/prepass_base.pt", "kto_ref": "ref",
                           "drop_zero_variance": True, "out_dir": "runs/r1_kto_nozv", **KTO}},
    # ---- bonus: round 3 (from the round-2 policy that sampled round 2: $R2_BEST) ----
    "r3_prepass": {"rl": {"stage": "prepass", "rollouts": [R1, R2], "init_adapter": "runs/${R2_BEST}/adapter",
                          "out": "runs/round2/prepass_r2.pt", "time_limit_min": 34}},
    "r3_dpo": {"training": {"lr": 2.0e-5},
               "rl": {"stage": "dpo", "pairs": ["runs/round2/pairs.jsonl"], "logprobs": "runs/round2/prepass_r2.pt",
                      "dpo_ref": "old", "init_adapter": "runs/${R2_BEST}/adapter", "out_dir": "runs/r3_dpo", **DPO}},
    "r3_b2": {"training": {"lr": 3.0e-5},
              "rl": {"stage": "pg", "rollouts": [R2, R1], "logprobs": "runs/round2/prepass_r2.pt",
                     "init_adapter": "runs/${R2_BEST}/adapter", "out_dir": "runs/r3_b2", "naive": False, **PG}},
}

# bonus: Llama-3.2-3B-Instruct + QLoRA, one round from its own base (same tasks, settings and losses)
RUNS_3B = {
    "3b_r1_prepass": {"model": M3B, "rl": {"stage": "prepass", "rollouts": [R0_3B], "out": "runs/3b/round0/prepass_base.pt",
                                          "time_limit_min": 34}},
    "3b_r1_dpo": {"model": M3B, "training": {"lr": 2.0e-5},
                  "rl": {"stage": "dpo", "pairs": ["runs/3b/round0/pairs.jsonl"], "logprobs": "runs/3b/round0/prepass_base.pt",
                         "dpo_ref": "ref", "out_dir": "runs/3b/r1_dpo", **DPO, "export_merged": False}},
    "3b_r1_b2": {"model": M3B, "training": {"lr": 3.0e-5},
                 "rl": {"stage": "pg", "rollouts": [R0_3B], "logprobs": "runs/3b/round0/prepass_base.pt",
                        "out_dir": "runs/3b/r1_b2", "naive": False, **PG, "export_merged": False}},
}
RUNS.update(RUNS_3B)

# CPU smoke tests: same script and stages, a tiny random Llama with the Llama-3 vocabulary, fp32
SMOKE_MODEL = {"name": "runs/_tiny_llama", "dtype": "float32", "attn_impl": "eager"}
SR = {"path": "runs/_smoke_r0/rollouts.jsonl", "tag": "r0"}
SMOKE = {
    "smoke_prepass": {"rl": {"stage": "prepass", "rollouts": [SR], "out": "runs/_smoke_r0/prepass.pt"}},
    "smoke_b2": {"rl": {"stage": "pg", "rollouts": [SR], "logprobs": "runs/_smoke_r0/prepass.pt",
                        "out_dir": "runs/_smoke_b2", "save_in_dry_run": True, **PG, "tasks_per_step": 2}},
    "smoke_naive": {"rl": {"stage": "pg", "rollouts": [SR], "logprobs": "runs/_smoke_r0/prepass.pt",
                           "out_dir": "runs/_smoke_naive", "naive": True, **PG, "tasks_per_step": 2}},
    "smoke_dpo": {"rl": {"stage": "dpo", "pairs": ["runs/_smoke_r0/pairs.jsonl"], "logprobs": "runs/_smoke_r0/prepass.pt",
                         "dpo_ref": "ref", "out_dir": "runs/_smoke_dpo", "save_in_dry_run": True, **DPO,
                         "pairs_per_step": 4, "pairs_per_micro": 2}},
    "smoke_kto": {"rl": {"stage": "kto", "rollouts": [SR], "logprobs": "runs/_smoke_r0/prepass.pt", "kto_ref": "ref",
                         "out_dir": "runs/_smoke_kto", "save_in_dry_run": True, **KTO, "completions_per_step": 8,
                         "completions_per_micro": 4}},
    "smoke_r2_prepass": {"rl": {"stage": "prepass", "rollouts": [SR], "init_adapter": "runs/_smoke_b2/adapter",
                                "out": "runs/_smoke_r0/prepass_r1.pt"}},
}


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def main() -> None:
    for name, over in RUNS.items():
        (HERE / f"{name}.yaml").write_text(f"# generated by configs/make_configs.py\n" +
                                           yaml.safe_dump(merge(BASE, over), sort_keys=False))
    (HERE / "smoke").mkdir(exist_ok=True)
    for name, over in SMOKE.items():
        cfg = merge(merge(BASE, {"model": SMOKE_MODEL}), over)
        (HERE / "smoke" / f"{name}.yaml").write_text("# generated by configs/make_configs.py\n" +
                                                     yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", len(RUNS), "configs +", len(SMOKE), "smoke configs")


if __name__ == "__main__":
    main()
