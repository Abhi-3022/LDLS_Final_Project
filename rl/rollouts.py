"""Run rl-sampler on CPU and turn its output into rollout rows (Lec27 row + off-policy fields).

Row format (extends lab/train/sample_rollouts.py so calibrate.py and mine_pairs.py still work):
    task_id, model, temperature, max_tokens, completions          <- Lec27
    token_ids          one list per completion (completion tokens only, incl. a final <|eot_id|>)
    behavior_logprobs  per token, log mu(y_t | x, y_<t) under the full sampling chain
    rewards            per completion (our verifier, env/my_env.py)
    finish_reason      stop | length
    prompt_ids         the exact prompt tokens mu conditioned on (pruned prompt in A2 mode)
    sampler            model file, quantization, settings, round, seed, ...
"""

from __future__ import annotations

import json
import os
import resource
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import paths, prompts

# ---------------------------------------------------------------------------------------------
# CPU placement (Project 1 protocol): socket 0, physical cores, memory on NUMA node 0.
# Core 1 of the login node is permanently busy with the cluster's storage daemon, so it is skipped.
# Portable: only cores this process may use (a SLURM job gets a subset) are chosen; numactl is used
# when installed (cores + memory binding), else taskset (cores only), else no pinning.
# ---------------------------------------------------------------------------------------------
CORES = [int(c) for c in os.environ.get("CORES", "0 " + " ".join(map(str, range(2, 56)))).split()]
NODE = int(os.environ.get("NODE", "0"))


def usable_cores() -> list[int]:
    allowed = set(os.sched_getaffinity(0))
    pref = [c for c in CORES if c in allowed]
    return pref if len(pref) >= min(8, len(allowed)) else sorted(allowed)


def max_threads() -> int:
    return len(usable_cores())


def pin_prefix(threads: int) -> list[str]:
    cores = ",".join(map(str, usable_cores()[:threads]))
    if shutil.which("numactl"):
        return ["numactl", f"--physcpubind={cores}", f"--membind={NODE}"]
    if shutil.which("taskset"):
        return ["taskset", "-c", cores]
    return []


def pinning_used() -> str:
    return "numactl" if shutil.which("numactl") else ("taskset (no NUMA membind)" if shutil.which("taskset") else "none")


def time_prefix() -> list[str]:
    return ["/usr/bin/time", "-v"] if Path("/usr/bin/time").exists() else []


def run_sampler(jobs: list[dict], out_dir: Path, *, mode: str = "shared", G: int = paths.G,
                max_new: int = paths.MAX_NEW, seed: int = 1234, threads: int = 32, tasks_per_batch: int = 4,
                model: Path = paths.GGUF_Q4, lora: Path | None = None, temp: float = paths.TEMPERATURE,
                tag: str = "sample", extra_args: list[str] | None = None) -> dict:
    """Write jobs, run rl-sampler pinned, return {'out': raw jsonl, 'stats': dict incl. peak RSS}."""
    if threads > max_threads():
        print(f"[rollouts] only {max_threads()} usable cores here: using {max_threads()} threads instead of {threads}")
        threads = max_threads()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_f, raw_f, stats_f, log_f = (out_dir / f"{tag}.{s}" for s in ("jobs.jsonl", "raw.jsonl", "stats.json", "log"))
    with jobs_f.open("w") as f:
        for j in jobs:
            row = {"id": j["id"], "prompt_ids": j["prompt_ids"], "group": j.get("group", "all"),
                   "group_prefix_len": j.get("group_prefix_len", 0)}
            if "token_ids" in j:
                row["token_ids"] = j["token_ids"]
            f.write(json.dumps(row) + "\n")
    cmd = [str(paths.SAMPLER), "-m", str(model), "--jobs", str(jobs_f), "--out", str(raw_f), "--stats", str(stats_f),
           "--mode", mode, "-G", str(G), "--max-new", str(max_new), "--seed", str(seed), "-t", str(threads),
           "--tasks-per-batch", str(tasks_per_batch), "--temp", str(temp)]
    if lora:
        cmd += ["--lora", str(lora)]
    cmd += extra_args or []
    full = time_prefix() + pin_prefix(threads) + cmd
    t0 = time.time()
    with log_f.open("w") as lf:
        lf.write("$ " + shlex.join(full) + "\n")
        lf.flush()
        rc = subprocess.run(full, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log = log_f.read_text()
        if rc in (132, -4) or "signal 4" in log:
            raise RuntimeError(
                f"rl-sampler died with an illegal instruction on {os.uname().nodename}: build/ was compiled with "
                "-march=native on another CPU. Build it on this node and point RL_SAMPLER at it:\n"
                f"  PATH={paths.PROJ}/.venv/bin:$PATH cmake -S sampler -B build-$(hostname) -G Ninja -DCMAKE_BUILD_TYPE=Release "
                "&& cmake --build build-$(hostname) -j 32\n  export RL_SAMPLER=$PWD/build-$(hostname)/bin/rl-sampler")
        if rc == 127:
            raise RuntimeError(f"a command was not found (rc=127); see {log_f}")
        raise RuntimeError(f"rl-sampler failed (rc={rc}); see {log_f}")
    stats = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    log = log_f.read_text()
    for line in log.splitlines():
        line = line.strip()
        if line.startswith("Maximum resident set size"):
            stats["peak_rss_gb"] = int(line.split(":")[1]) / 1024 / 1024
        if line.startswith("Major (requiring I/O) page faults"):
            stats["major_faults"] = int(line.split(":")[1])
    stats["command"] = shlex.join(full)
    stats["pinning"] = pinning_used()
    stats["host"] = os.uname().nodename
    stats["wall_s_outer"] = time.time() - t0
    stats_f.write_text(json.dumps(stats, indent=2))
    return {"out": raw_f, "stats": stats, "jobs": jobs_f}


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------
# scoring (parallel: every completion runs SQL on three databases)
# ---------------------------------------------------------------------------------------------
_ENV = None


def _score(args):
    global _ENV
    if _ENV is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("my_env", paths.ENV_FILE)
        _ENV = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_ENV)
    text, task = args
    score, info = _ENV.reward(text, task)
    return float(score), info.get("error")


def score_all(items: list[tuple[str, dict]], workers: int = 16) -> list[tuple[float, str | None]]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_score, items, chunksize=16))


def assemble(jobs: list[dict], raw_path: Path, tasks: dict, sampler_meta: dict, tok=None,
             workers: int = 16) -> list[dict]:
    """Decode token ids with the HF tokenizer, score with the verifier, build rollout rows."""
    tok = tok or prompts.get_tokenizer()
    by_id = {j["id"]: j for j in jobs}
    raw = read_jsonl(raw_path)
    texts = [[tok.decode(t, skip_special_tokens=True) for t in r["token_ids"]] for r in raw]
    flat = [(c, tasks[r["id"]]) for r, cs in zip(raw, texts) for c in cs]
    scores = score_all(flat, workers=workers)
    rows, k = [], 0
    for r, cs in zip(raw, texts):
        n = len(cs)
        sc = scores[k:k + n]
        k += n
        job = by_id[r["id"]]
        rows.append({
            "task_id": r["id"],
            "model": sampler_meta.get("model_name", paths.MODEL_ID),
            "temperature": sampler_meta.get("temperature", paths.TEMPERATURE),
            "max_tokens": sampler_meta.get("max_new_tokens", paths.MAX_NEW),
            "completions": cs,
            "token_ids": r["token_ids"],
            "behavior_logprobs": r["behavior_logprobs"],
            "rewards": [s for s, _ in sc],
            "verifier_errors": [e for _, e in sc],
            "finish_reason": r["finish_reason"],
            "prompt_ids": job["prompt_ids"],
            "tables": job.get("tables"),
            "sampler": sampler_meta,
        })
    return rows


def sampler_meta(stats: dict, *, round_: int, seed: int, model: Path, lora: Path | None, pruned: bool) -> dict:
    s = dict(stats.get("sampler", {}))
    s.update({"model_name": paths.MODEL_ID, "model_file": str(model), "lora": str(lora) if lora else None,
              "quantization": "Q4_K_M", "round": round_, "seed": seed, "pruned_schema": pruned,
              "chat_date": paths.CHAT_DATE, "max_new_tokens": stats.get("sampler", {}).get("max_new_tokens", paths.MAX_NEW)})
    return s


def peak_rss_self_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
