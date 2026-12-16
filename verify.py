"""Offline evidence audit. Does not evaluate the model or require the dataset."""

import json
from pathlib import Path
from statistics import mean, stdev

from lock import digest, verify_sources

verify_sources()
manifest = json.loads(Path("MANIFEST.json").read_text())
for name, file_sha in manifest.items():
    if digest(name) != file_sha:
        raise RuntimeError("Changed file " + name)
fits = json.loads(Path("evidence/fits.json").read_text())["runs"]
assert [r["seed"] for r in fits] == [17, 43, 79, 131, 211]
assert len(set(r["model"] for r in fits)) == 5
for split in ("validation", "test"):
    scores = json.loads(Path("evidence/" + split + "_scores.json").read_text())
    runs = scores["runs"]
    assert len(set(r["order_sha"] for r in runs)) == 5
    for fit, run in zip(fits, runs, strict=True):
        assert fit["seed"] == run["seed"] and fit["model"] == run["model"]
        assert run["dates"] == scores["dates"] and 0 <= run["mean"] <= 1
        n = (run["dates"] + 1) // 2
        assert (
            abs(
                (run["first_half"] * n + run["second_half"] * (run["dates"] - n))
                / run["dates"]
                - run["mean"]
            )
            < 1e-12
        )
    values = [r["mean"] for r in runs]
    assert abs(mean(values) - scores["mean"]) < 1e-12
    assert abs(stdev(values) - scores["sd"]) < 1e-12
    print(split, scores["mean"], scores["sd"])
print("Evidence hashes, seed alignment, split summaries and sample SD verified")
