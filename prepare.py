"""Stream official v1 data into bounded arrays. Development stops at the validation boundary."""

import hashlib
import json
import sys
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from tgb.nodeproppred.dataset import NodePropPredDataset
from tgb.utils.info import DATA_NUM_CLASSES, DATA_URL_DICT, DATA_VERSION_DICT
from tgb.utils.pre_process import load_edgelist_sr, load_label_dict

ROOT = Path("data")
NAME = "tgbn-reddit"
C = DATA_NUM_CLASSES[NAME]
DAY = 86400
EDGE = np.dtype([("t", "<i4"), ("u", "<u2"), ("i", "<u2")])
LABEL = np.dtype(EDGE.descr + [("y", "<f4")])
ARCHIVE_SHA = "baca03421224661fd5dfa207a763af3f399dfa99f717995ab413347620a8867f"


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode(values, mapping):
    for token in values.unique():
        mapping.setdefault(token, len(mapping))
    assert len(mapping) < 65536
    return values.map(mapping).to_numpy(np.uint16)


def edges(z):
    users, items = {}, {}
    count, prev = 0, 0
    member = NAME + "_edgelist.csv"
    with z.open(member) as src, open(ROOT / "events.bin", "wb") as out:
        for part in pd.read_csv(
            src,
            chunksize=500000,
            usecols=[0, 1, 2],
            dtype={"ts": np.int32, "user": str, "subreddit": str},
            keep_default_na=False,
        ):
            block = np.empty(len(part), dtype=EDGE)
            block["t"] = part.ts
            block["u"] = encode(part.user, users)
            block["i"] = encode(part.subreddit, items)
            assert block["t"][0] >= prev and np.all(np.diff(block["t"]) >= 0)
            prev = block["t"][-1]
            count += len(block)
            block.tofile(out)
    print("edges/users/classes", count, len(users), len(items))
    assert count == 27174118 and len(items) == C == 698
    # Run the official parser on a real prefix, including the official user offset.
    with z.open(member) as src, tempfile.NamedTemporaryFile(dir=ROOT) as tmp:
        tmp.writelines(src.readline() for _ in range(10001))
        tmp.flush()
        df, _, uid, iid = load_edgelist_sr(tmp.name, label_size=C)
        head = events()[: len(df)]
        for exp, actual in [
            (df.ts, head["t"]),
            (df.u - C, head["u"]),
            (df.i, head["i"]),
        ]:
            np.testing.assert_array_equal(exp, actual)
        assert all(users[k] + C == v for k, v in uid.items())
        assert all(items[k] == v for k, v in iid.items())
    np.savez(ROOT / "ids.npz", users=list(users), items=list(items))


def events():
    return np.memmap(ROOT / "events.bin", mode="r", dtype=EDGE)


def split_info():
    ts = events()["t"].copy()
    masks = NodePropPredDataset.generate_splits(None, {"timestamps": ts})
    sizes = [int(m.sum()) for m in masks]
    start = 0
    for size, mask in zip(sizes, masks):
        assert mask[start : start + size].all()
        start += size
    assert start == len(ts)
    cuts = [int(ts[end - 1]) for end in np.cumsum(sizes)]
    assert np.array_equal(np.searchsorted(ts, cuts, side="right"), np.cumsum(sizes))
    print("official edge counts", sizes, "last edges", cuts)
    return sizes, cuts


def group_labels(block):
    # The official dictionary retains the insertion order of users.
    u, pos, inv = np.unique(block["u"], return_index=True, return_inverse=True)
    order = np.argsort(pos)
    truth = np.zeros((len(u), C), np.float32)
    truth[inv, block["i"]] = block["y"]
    return u[order].copy(), truth[order]


def labels(z, last, stage):
    with np.load(ROOT / "ids.npz") as ids:
        users, items = (
            {key: i for i, key in enumerate(ids[name])} for name in ("users", "items")
        )
    member = next(n for n in z.namelist() if n.endswith(".csv") and "node" in n)
    count = 0
    buff = np.empty(200000, dtype=LABEL)
    prev = 0
    with z.open(member) as src, open(ROOT / (stage + ".bin"), "wb") as out:
        header = src.readline()
        for line in src:
            ts, _, rest = line.partition(b",")
            t = int(ts)
            if t >= last:
                break  # Batch trigger is strictly greater. No decoding of later labels.
            assert t >= prev
            prev = t
            user, sub, y = rest.split(b",")
            buff[count % len(buff)] = (
                t,
                users[user.decode()],
                items[sub.decode()],
                float(y),
            )
            count += 1
            if count % len(buff) == 0:
                buff.tofile(out)
        buff[: count % len(buff)].tofile(out)
    print("label rows", count)
    with z.open(member) as src, tempfile.NamedTemporaryFile(dir=ROOT) as tmp:
        assert src.readline() == header
        tmp.write(header)
        size = min(count, 5000)
        tmp.writelines(src.readline() for _ in range(size))
        tmp.flush()
        truth = load_label_dict(tmp.name, {k: v + C for k, v in users.items()}, items)
        prefix = label_array(stage)[:size]
        assert list(truth) == np.unique(prefix["t"]).tolist()
        for ts, by_user in truth.items():
            u, y = group_labels(prefix[prefix["t"] == ts])
            np.testing.assert_array_equal(u + C, list(by_user))
            np.testing.assert_array_equal(
                y, np.array(list(by_user.values()), dtype="f4")
            )


def label_array(stage):
    return np.memmap(ROOT / (stage + ".bin"), mode="r", dtype=LABEL)


def schedule(ts, sizes, dates):
    # Match the example's 200-edge PyG schedule, including split remainders.
    start = j = 0
    for size in sizes:
        end = start + size
        for stop in range(start, end, 200):
            if j < len(dates) and ts[min(stop + 200, end) - 1] > dates[j]:
                j += 1
        yield j
        start = end


def batches(stage="validation"):
    info = json.loads((ROOT / (stage + ".json")).read_text())
    rows = label_array(stage)
    for d, (a, b) in enumerate(zip(info["offsets"], info["offsets"][1:])):
        split = (
            "train"
            if d < info["ends"][0]
            else ("validation" if d < info["ends"][1] else "test")
        )
        yield d, int(rows["t"][a]), split, rows[a:b]


def prepare(stage):
    start = time.monotonic()
    assert C == 698 and version("py-tgb") == "2.3.0" and DATA_VERSION_DICT[NAME] == 1
    archive = ROOT / "reddit.zip"
    assert sha(archive) == ARCHIVE_SHA
    with zipfile.ZipFile(archive) as z:
        if stage == "validation":
            edges(z)
        sizes, cuts = split_info()
        last = cuts[1] if stage == "validation" else cuts[-1]
        labels(z, last, stage)
    rows = label_array(stage)
    offsets = np.r_[0, np.flatnonzero(np.diff(rows["t"])) + 1, len(rows)]
    dates = rows["t"][offsets[:-1]]
    ends = list(schedule(events()["t"], sizes, dates))
    assert ends[-1] == len(dates)
    assert ends == np.searchsorted(dates, cuts, side="left").tolist()
    if stage == "final":
        prefix = label_array("validation")
        assert np.array_equal(rows[: len(prefix)], prefix)
        assert (
            json.loads((ROOT / "validation.json").read_text())["ends"][:2] == ends[:2]
        )
    record = dict(
        sizes=sizes,
        cuts=cuts,
        ends=ends,
        offsets=offsets.tolist(),
        event_sha=sha(ROOT / "events.bin"),
        label_sha=sha(ROOT / (stage + ".bin")),
    )
    (ROOT / (stage + ".json")).write_text(json.dumps(record))
    print("cumulative date counts", ends, "elapsed", time.monotonic() - start)


if __name__ == "__main__":
    if sys.argv[1:] == ["url"]:
        print(DATA_URL_DICT[NAME])
    elif sys.argv[1:] == ["validation"]:
        prepare("validation")
    elif sys.argv[1:] == ["final"]:
        from lock import verify_lock

        verify_lock()
        prepare("final")
    else:
        raise SystemExit("expected url, validation or final")
