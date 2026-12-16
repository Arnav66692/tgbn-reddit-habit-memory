"""Training sample and bounded validation cache for rapid development."""

import json
import sys
import time
from contextlib import ExitStack

import numpy as np

from feedback import FEATURES, F, feedback_stream
from metric import DISCOUNT, ideal, rss_mib, summary
from prepare import ROOT, group_labels

K = 16
BURN = 42
GAP = 8
PER_DAY = 180
SEEDS = (17, 43, 79, 131, 211)


def compress(x):
    # Feature storage and inference use the same rounding.
    return np.minimum(x, 65504).astype("<f2")


def fit_days():
    end = json.loads((ROOT / "validation.json").read_text())["ends"][0]
    return range(BURN, end - GAP)


def make_samples(train_only=False):
    rng = np.random.default_rng(20261215)
    dates = fit_days()
    counts = {"train": []} if train_only else {"train": [], "validation": []}
    start = time.monotonic()
    with ExitStack() as stack:
        outputs = {
            (name, key): stack.enter_context((ROOT / f"{name}.{key}").open("wb"))
            for name in counts
            for key in ("x", "y")
        }
        for day, t, split, block, hist in feedback_stream():
            if train_only and split != "train":
                break
            if split == "train" and day not in dates:
                continue
            users, y = group_labels(block)
            if split == "train":
                choose = rng.choice(len(users), min(PER_DAY, len(users)), replace=False)
                users, y = users[choose], y[choose]
            ids, x = hist.rank(users, K, t)
            target = np.take_along_axis(y, ids, axis=1) / ideal(y)[:, None]
            assert np.isfinite(target).all() and target.max() <= 1.000001
            compress(x).tofile(outputs[split, "x"])
            target.astype("<f4").tofile(outputs[split, "y"])
            counts[split].append(len(users))
            if day % 100 == 0:
                print(
                    day,
                    split,
                    sum(counts[split]),
                    round(time.monotonic() - start, 1),
                    round(rss_mib()),
                )
    rec = dict(
        counts=counts,
        features=FEATURES,
        k=K,
        seconds=time.monotonic() - start,
        mib=rss_mib(),
    )
    (ROOT / "samples.json").write_text(json.dumps(rec))
    print({key: sum(c) for key, c in counts.items()}, rec["seconds"], rec["mib"])


def arrays(split):
    meta = json.loads((ROOT / "samples.json").read_text())
    assert meta["k"] == K and meta["features"] == FEATURES
    counts = meta["counts"][split]
    n = sum(counts)
    x = np.memmap(ROOT / f"{split}.x", "<f2", "r", shape=(n, K, F))
    y = np.memmap(ROOT / f"{split}.y", "<f4", "r", shape=(n, K))
    return x, y, np.r_[0, np.cumsum(counts)]


def rank_score(y, s):
    order = np.argsort(-s, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(y, order, axis=1) @ DISCOUNT


def controls():
    x, y, limits = arrays("validation")
    scores = {}
    for a, b in zip(limits, limits[1:]):
        part = x[a:b].astype("f4")

        def get(name):
            return part[:, :, FEATURES.index(name)]

        options = {
            "retrieval": get("priority"),
            "ema": get("ema"),
            "coverage_ceiling": y[a:b],
        }
        for key in ("share", "root", "presence"):
            for h in ("1p5", "5", "14", "42", "126"):
                options[key + str(h)] = get(key + str(h))
        for key, s in options.items():
            scores.setdefault(key, []).append(float(rank_score(y[a:b], s).mean()))
    out = {key: summary(vals) for key, vals in scores.items()}
    print(json.dumps({key: round(score["mean"], 7) for key, score in out.items()}))
    (ROOT / "controls.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        make_samples(train_only=True)
    elif not sys.argv[1:]:
        make_samples()
        controls()
    else:
        raise SystemExit("expected train or no arguments")
