"""Bind the benchmark procedure and validation evidence before the single final run."""

import hashlib
import json
from pathlib import Path

FILES = [
    "env.sh",
    "requirements.txt",
    "prepare.py",
    "habits.cpp",
    "feedback.py",
    "samples.py",
    "ranker.py",
    "metric.py",
    "evaluate.py",
    "checks.py",
    "lock.py",
    "reproduce.sh",
    "PROTOCOL.md",
    "evidence/validation_scores.json",
    "evidence/fits.json",
    "evidence/selection.json",
    "evidence/environment.json",
    "evidence/alignment.json",
    "research/alignment.py",
    "research/memory.cpp",
    "research/screen.py",
    "research/stream.py",
]
ROOT = Path("data")


def digest(file):
    with open(file, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_sources():
    recorded = json.loads(Path("FREEZE.json").read_text())["sha256"]
    if recorded != {p: digest(p) for p in FILES}:
        raise RuntimeError("Frozen files changed")


def verify_lock():
    verify_sources()
    frozen = json.loads(Path("FREEZE.json").read_text())
    fits = json.loads((ROOT / "fits.json").read_text())["runs"]
    val = json.loads((ROOT / "validation_scores.json").read_text())["runs"]
    expected = json.loads(Path("evidence/validation_scores.json").read_text())["runs"]
    if len(val) != 5 or len(fits) != 5 or len(expected) != 5:
        raise RuntimeError("Five independent fits required")
    for fit, run, ref in zip(fits, val, expected, strict=True):
        seed = ref["seed"]
        if not (
            fit["seed"] == run["seed"] == seed
            and digest(ROOT / f"seed-{seed}.txt")
            == fit["model"]
            == run["model"]
            == ref["model"]
            and run["order_sha"] == ref["order_sha"]
            and abs(run["mean"] - ref["mean"]) < 1e-12
        ):
            raise RuntimeError("Reproduction differs from frozen validation")
    for path, expected_hash in frozen["working_inputs"].items():
        if digest(ROOT / path) != expected_hash:
            raise RuntimeError("Incorrect development input: " + path)


if __name__ == "__main__":
    verify_lock()
    print(
        "Frozen sources, data hashes, five model hashes and validation outputs verified"
    )
