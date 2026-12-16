"""Inspect alignment on sampled training queries without reading test targets."""

import json

import numpy as np

from prepare import DAY, ROOT, C, batches, events, group_labels


def main():
    meta = json.loads((ROOT / "validation.json").read_text())
    # All labels sampled here are training labels. The last event window
    # crosses into validation, so restrict the event stream at its end.
    e = events()[: sum(meta["sizes"][:2])]
    ts = e["t"].copy()
    end = meta["ends"][0]
    samples = []
    for day, t, part, block in batches():
        if part != "train":
            break
        if day % max(1, end // 8):
            continue
        users, y = group_labels(block)
        start, stop = np.searchsorted(ts, [t + 5 * DAY, t + 6 * DAY])
        assert start < stop < len(ts)
        window = e[start:stop]
        observed = np.unique(window["u"].astype(np.int64) * C + window["i"])
        query_keys = users.astype(np.int64)[:, None] * C + np.arange(C)
        present = np.isin(query_keys, observed, kind="table")
        samples.append(
            {
                "training_index": day,
                "queries": len(users),
                "past_train_cutoff": bool(t + 6 * DAY > meta["cuts"][0]),
                "mean_share_in_window": float((y * present).sum(axis=1).mean()),
            }
        )
    print(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
