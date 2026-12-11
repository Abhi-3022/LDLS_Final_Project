"""SHA-256 manifest of the large files that are not committed (rollouts, evaluation outputs, adapters, GGUF model).

    python scripts/hash_artifacts.py            -> results/hashes.sha256  (sha256sum format, with sizes in results/hashes.csv)
    python scripts/hash_artifacts.py --check    -> re-hash and report any file that differs or is missing

Another team can check their copy with  sha256sum -c results/hashes.sha256  (Linux) or with --check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = [
    "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "rollouts/*.jsonl",
    "eval/*.jsonl",
    "runs/*/adapter/*.safetensors",
    "runs/*/adapter/adapter_config.json",
    "runs/*/adapter.gguf",
    "runs/*/metrics.csv",
    "runs/c5/*",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files():
    seen = []
    for pat in PATTERNS:
        for p in sorted(ROOT.glob(pat)):
            if p.is_file() and p not in seen:
                seen.append(p)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    man = ROOT / "results" / "hashes.sha256"
    if args.check:
        bad = 0
        for line in man.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            p = ROOT / rel
            if not p.exists():
                print("MISSING ", rel)
                bad += 1
            elif sha256(p) != digest:
                print("CHANGED ", rel)
                bad += 1
        print("all files match" if bad == 0 else f"{bad} file(s) differ")
        raise SystemExit(1 if bad else 0)
    rows = []
    for p in files():
        rel = p.relative_to(ROOT).as_posix()
        rows.append((sha256(p), rel, p.stat().st_size))
    man.write_text("".join(f"{d}  {r}\n" for d, r, _ in rows), encoding="utf-8")
    with (ROOT / "results" / "hashes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256"])
        for d, r, s in rows:
            w.writerow([r, s, d])
    print(f"{len(rows)} files, {sum(s for _, _, s in rows) / 1e6:.1f} MB -> {man}")


if __name__ == "__main__":
    main()
