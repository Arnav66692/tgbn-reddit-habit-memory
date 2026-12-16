"""Regression of ideal-DCG-normalized relevance, using train-only randomized trees."""

import hashlib
import json
import time

import lightgbm as lgb
import numpy as np

from feedback import FEATURES, F
from metric import rss_mib, summary
from prepare import ROOT
from samples import SEEDS, K, arrays, rank_score

ROUNDS = 144
STRIDE = 2


def config(seed, objective="cross_entropy", leaves=31, rate=0.1):
    return dict(
        objective=objective,
        num_leaves=leaves,
        learning_rate=rate,
        feature_fraction=0.78,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_data_in_leaf=300,
        lambda_l2=3.0,
        max_bin=127,
        seed=seed,
        num_threads=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def fingerprint(model):
    return hashlib.sha256(model.model_to_string().encode()).hexdigest()


def train(seed, rounds, stride=1, **kwargs):
    x, y, _ = arrays("train")
    x = x[::stride].astype("f4").reshape(-1, F)
    y = y[::stride].flatten()
    data = lgb.Dataset(x, label=y, feature_name=FEATURES)
    del x, y
    model = lgb.train(config(seed, **kwargs), data, num_boost_round=rounds)
    return model


def score_model(model, iters):
    x, y, limits = arrays("validation")
    scores = {i: [] for i in iters}
    for a, b in zip(limits, limits[1:]):
        arr = x[a:b].astype("f4").reshape(-1, F)
        raw = np.zeros((b - a) * K)
        start = 0
        for stop in iters:
            raw += model.predict(
                arr,
                start_iteration=start,
                num_iteration=stop - start,
                raw_score=True,
                num_threads=1,
            )
            val = rank_score(y[a:b], raw.reshape(-1, K)).mean()
            scores[stop].append(float(val))
            start = stop
    return {str(i): summary(vals) for i, vals in scores.items()}


def experiment(name, iters, stride=1, seed=SEEDS[0], **kwargs):
    start = time.monotonic()
    model = train(seed, max(iters), stride=stride, **kwargs)
    train_time = time.monotonic() - start
    print(name, "fit", round(train_time, 2), round(rss_mib()))
    print(
        sorted(
            zip(FEATURES, model.feature_importance("gain").tolist()),
            key=lambda pair: -pair[1],
        )[:15]
    )
    scores = score_model(model, iters)
    result = dict(
        name=name,
        stride=stride,
        params=config(seed, **kwargs),
        fit_seconds=train_time,
        total_seconds=time.monotonic() - start,
        mib=rss_mib(),
        scores=scores,
        model=fingerprint(model),
    )
    print(result)
    (ROOT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    experiment("feedback_2", [32, 64, 96, 144], stride=2)
