"""Full-vector TGB scoring. All five fits share only the deterministic past-label memory."""

import hashlib
import json
import sys
import time
from collections import defaultdict

import lightgbm as lgb
import numpy as np

from feedback import feedback_stream
from metric import checked_score, rss_mib, summary
from prepare import ROOT, C, group_labels, sha
from ranker import ROUNDS, STRIDE, fingerprint, train
from samples import SEEDS, K, compress


def model_path(seed):
    return ROOT / f"seed-{seed}.txt"


def fit():
    runs = []
    for seed in SEEDS:
        start = time.monotonic()
        model = train(seed, ROUNDS, stride=STRIDE)
        path = model_path(seed)
        path.write_bytes(model.model_to_string().encode())
        assert fingerprint(model) == sha(path)
        info = model.dump_model()
        leaves = sum(tree["num_leaves"] for tree in info["tree_info"])
        result = {
            "seed": seed,
            "seconds": time.monotonic() - start,
            "model": sha(path),
            "trees": model.num_trees(),
            "leaves": leaves,
            "splits": leaves - model.num_trees(),
        }
        assert result["trees"] == ROUNDS
        runs.append(result)
        print("fit", result)
    assert len({r["model"] for r in runs}) == 5
    (ROOT / "fits.json").write_text(
        json.dumps({"runs": runs, "peak_mib": rss_mib()}, indent=2) + "\n"
    )


def ordered_users(block):
    _, pos = np.unique(block["u"], return_index=True)
    return block["u"][np.sort(pos)]


def load_fits():
    models = {}
    meta = json.loads((ROOT / "fits.json").read_text())
    assert [r["seed"] for r in meta["runs"]] == list(SEEDS)
    for run in meta["runs"]:
        seed = run["seed"]
        model = lgb.Booster(model_file=str(model_path(seed)))
        assert sha(model_path(seed)) == run["model"] == fingerprint(model)
        models[seed] = model
    return models


def score(split):
    assert split in ("validation", "test")
    stage = "final" if split == "test" else split
    start = time.monotonic()
    models = load_fits()
    before = {seed: fingerprint(m) for seed, m in models.items()}
    digests = {seed: hashlib.sha256() for seed in models}
    elapsed = defaultdict(float)
    values = defaultdict(list)
    total = dates = 0
    for d, t, part, block, memory in feedback_stream(stage):
        if split != part:
            continue
        # No weights or subreddit IDs from this date enter retrieval or prediction.
        users = ordered_users(block)
        ids, x = memory.rank(users, K, t)
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0) or ids.max() >= C:
            raise ValueError("invalid shortlist")
        arr = compress(x).astype("f4").reshape(len(users) * K, -1)
        orders = {}
        for seed, model in models.items():
            tick = time.monotonic()
            scores = model.predict(arr, raw_score=True, num_threads=1).reshape(
                len(users), K
            )
            if not np.isfinite(scores).all():
                raise ValueError("non-finite prediction")
            ranks = np.argsort(-scores, axis=1, kind="stable")
            orders[seed] = np.take_along_axis(ids, ranks, axis=1)
            digests[seed].update(orders[seed].astype("<u2", copy=False).tobytes())
            elapsed[seed] += time.monotonic() - tick
        # Only now evaluate. Feedback becomes visible on the next generator step.
        source, y = group_labels(block)
        np.testing.assert_array_equal(users, source)
        for seed in models:
            tick = time.monotonic()
            values[seed].append(checked_score(y, orders[seed]))
            elapsed[seed] += time.monotonic() - tick
        total += len(users)
        dates += 1
        if dates == 1 or dates % 10 == 0:
            print(
                split,
                dates,
                "dates scored",
                round(time.monotonic() - start, 1),
                "seconds",
                round(rss_mib()),
                "MiB",
            )
    ends = json.loads((ROOT / (stage + ".json")).read_text())["ends"]
    idx = 2 if split == "test" else 1
    assert dates == ends[idx] - ends[idx - 1] > 0
    runs = []
    for seed, model in models.items():
        assert fingerprint(model) == before[seed]
        runs.append(
            dict(
                seed=seed,
                model=before[seed],
                order_sha=digests[seed].hexdigest(),
                inference_and_scoring_seconds=elapsed[seed],
                **summary(values[seed]),
            )
        )
    assert len({r["order_sha"] for r in runs}) == 5
    means = np.array([r["mean"] for r in runs])
    result = dict(
        split=split,
        dates=dates,
        queries=total,
        runs=runs,
        seconds=time.monotonic() - start,
        peak_mib=rss_mib(),
        mean=float(means.mean()),
        sd=float(means.std(ddof=1)),
    )
    print(split, result)
    (ROOT / f"{split}_scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        fit()
    elif sys.argv[1:] == ["validation"]:
        score("validation")
    elif sys.argv[1:] == ["test"]:
        from lock import verify_lock

        verify_lock()
        score("test")
    else:
        raise SystemExit("expected fit, validation or test")
