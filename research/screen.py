"""Replay the optional event and previous-label validation screens."""

import json
import sys
import time

import lightgbm as lgb
import numpy as np

import feedback
import stream
from metric import ideal, rss_mib, summary
from prepare import ROOT, group_labels
from ranker import config, fingerprint
from samples import PER_DAY, SEEDS, K, compress, fit_days, rank_score

NAMES = ("tree_1", "feedback_1", "feedback_2")
ROUND_COUNTS = [32, 64, 96, 144]


def data(kind, split):
    dates = fit_days()
    event = kind == "tree_1"
    gen = stream.stream() if event else feedback.feedback_stream()
    rng = np.random.default_rng(20261215)
    for day, t, part, block, hist in gen:
        if part != split:
            if part == "validation":
                return
            continue
        if split == "train" and day not in dates:
            continue
        users, y = group_labels(block)
        if split == "train":
            draw = rng.choice(len(users), min(PER_DAY, len(users)), replace=False)[::2]
            users, y = users[draw], y[draw]
        ids, x = hist.rank(users, K) if event else hist.rank(users, K, t)
        target = np.take_along_axis(y, ids, axis=1) / ideal(y)[:, None]
        if kind == "feedback_1":
            x = x[:, :, :94]
        yield compress(x), target.astype("f4")


def screen(kind):
    start = time.monotonic()
    names = (
        stream.FEATURES
        if kind == "tree_1"
        else feedback.FEATURES[: 94 if kind == "feedback_1" else 108]
    )
    n = len(names)
    features, labels = zip(*data(kind, "train"))
    x = np.concatenate(features).astype("f4").reshape(-1, n)
    y = np.concatenate(labels).ravel()
    del features, labels
    train = lgb.Dataset(x, label=y, feature_name=names)
    del x, y
    model = lgb.train(config(SEEDS[0]), train, num_boost_round=max(ROUND_COUNTS))
    scores = {i: [] for i in ROUND_COUNTS}
    retrieval = []
    for x, y in data(kind, "validation"):
        retrieval.append(float(rank_score(y, x[:, :, 0]).mean()))
        arr = x.astype("f4").reshape(-1, n)
        prediction = np.zeros(len(arr))
        prev = 0
        for i in ROUND_COUNTS:
            prediction += model.predict(
                arr,
                start_iteration=prev,
                num_iteration=i - prev,
                raw_score=True,
                num_threads=1,
            )
            scores[i].append(float(rank_score(y, prediction.reshape(-1, K)).mean()))
            prev = i
    record = dict(
        name=kind,
        model=fingerprint(model),
        retrieval=summary(retrieval),
        scores={k: summary(v) for k, v in scores.items()},
        seconds=time.monotonic() - start,
        mib=rss_mib(),
    )
    print(record)
    (ROOT / f"screen_{kind}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in NAMES:
        raise SystemExit("Choose tree_1, feedback_1 or feedback_2")
    screen(sys.argv[1])
