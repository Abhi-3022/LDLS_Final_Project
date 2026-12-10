"""C1-C5 as runnable tests:  .venv/bin/python -m pytest tests -q

C2-C4 always run (CPU, tiny models).  C1 needs runs/round0 (round-0 rollouts), C5 needs a round-1
adapter (runs/r1_b2 or runs/r1_dpo); they are skipped until those exist.  Also: the lab verifier
tests and a trainer smoke test (the GPU script on CPU, tiny model, 2 optimizer steps).  Bonus: K1 (KTO
loss vs TRL's KTOTrainer) and the KTO stage in the smoke test.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ENV = {**os.environ, "HF_HUB_OFFLINE": "1"}


def run(*args, timeout=1800):
    p = subprocess.run([PY, *map(str, args)], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=timeout)
    print(p.stdout[-3000:], p.stderr[-3000:])
    return p.returncode


def test_verifier_lab_tests():
    assert run("lab/tools/test_verifier.py", "--env", "env/my_env.py") == 0


def test_c2_toy_bandit():
    assert run("checks/c2_toy_bandit.py") == 0


def test_c3_dpo_reference():
    assert run("checks/c3_dpo_reference.py") == 0


def test_c4_onpolicy_limit():
    assert run("checks/c4_onpolicy_limit.py") == 0


def test_k1_kto_reference():          # bonus: KTO loss = 0.5 at pi = ref, matches TRL's KTOTrainer
    assert run("checks/c6_kto_reference.py") == 0


@pytest.mark.skipif(not (ROOT / "runs/round0/sample.stats.json").exists(), reason="needs round-0 rollouts")
def test_c1_behaviour_logprobs():
    assert run("checks/c1_behavior_logprobs.py", "--run", "runs/round0") == 0


@pytest.mark.skipif(not any((ROOT / f"runs/{r}/adapter").exists() for r in ("r1_b2", "r1_dpo")),
                    reason="needs a round-1 adapter")
def test_c5_round_trip():
    r = "r1_b2" if (ROOT / "runs/r1_b2/adapter").exists() else "r1_dpo"
    assert run("checks/c5_round_trip.py", "--run", f"runs/{r}") == 0


@pytest.mark.skipif(not (ROOT / "runs/_smoke_r0/rollouts.jsonl").exists(), reason="needs smoke rollouts")
def test_trainer_smoke_cpu():
    sys.path.insert(0, str(ROOT / "checks"))
    from tiny import save_tiny
    save_tiny(ROOT / "runs/_tiny_llama")
    for cfg, dry in (("smoke_prepass", False), ("smoke_b2", True), ("smoke_naive", True), ("smoke_dpo", True),
                     ("smoke_kto", True), ("smoke_r2_prepass", False)):
        args = ["-m", "rl.train", "--config", f"configs/smoke/{cfg}.yaml", "--device", "cpu"] + (["--dry-run"] if dry else [])
        assert run(*args) == 0, cfg
