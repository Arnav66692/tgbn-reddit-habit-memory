"""Timestamp-mean scoring and independent top-ten checks."""

import json
import resource
import sys
import time

import numpy as np
from tgb.nodeproppred.evaluate import Evaluator

from prepare import NAME, ROOT, C, batches, group_labels

DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=float))
EVAL = Evaluator(name=NAME)


def ideal(y):
    high = np.partition(y, -10, axis=1)[:, -10:]
    return np.sort(high, axis=1)[:, ::-1] @ DISCOUNT


def ordered_hits(y, order):
    gain = np.take_along_axis(y, order[:, :10], axis=1) @ DISCOUNT
    return gain / np.maximum(ideal(y), 1.0e-30)


def dense(order):
    assert order.shape[1] >= 10
    pred = np.zeros((len(order), C), np.float32)
    pred[np.arange(len(order))[:, None], order] = np.arange(order.shape[1], 0, -1)
    return pred


def official(truth, prediction):
    return float(
        EVAL.eval(dict(y_true=truth, y_pred=prediction, eval_metric=["ndcg"]))["ndcg"]
    )


def checked_score(truth, order):
    pred = dense(order)
    actual = official(truth, pred)
    reference = ordered_hits(truth, order).mean()
    if abs(actual - reference) > 1.0e-10 or not np.isfinite(actual):
        raise ValueError((actual, reference))
    return actual


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def summary(scores):
    mid = (len(scores) + 1) // 2
    return dict(
        mean=sum(scores) / len(scores),
        first_half=float(np.mean(scores[:mid])),
        second_half=float(np.mean(scores[mid:])),
        dates=len(scores),
    )


def moving_average():
    """Replicate the organizer's immediate-label control on validation only."""
    nusers = len(np.load(ROOT / "ids.npz")["users"])
    mem = np.zeros((nusers, C), np.float32)
    seen = np.zeros(nusers, bool)
    scores, queries = [], 0
    start = time.monotonic()
    for day, ts, split, block in batches():
        u, y = group_labels(block)
        if split == "validation":
            scores.append(official(y, mem[u]))
            queries += len(u)
        old = seen[u]
        mem[u[old]] = (6 * mem[u[old]] + y[old]) / 7
        mem[u[~old]] = y[~old]
        seen[u] = True
    return dict(
        **summary(scores),
        queries=queries,
        seconds=time.monotonic() - start,
        mib=rss_mib(),
    )


if __name__ == "__main__":
    result = moving_average()
    print(result)
    (ROOT / "moving.json").write_text(json.dumps(result, indent=2) + "\n")
