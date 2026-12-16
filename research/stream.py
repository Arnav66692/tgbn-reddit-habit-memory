"""Causal feature stream. The compiled library receives only past edges and user indices."""

from ctypes import CDLL, c_int, c_void_p

import numpy as np

from prepare import EDGE, ROOT, batches, events

FEATURES = """priority rank relative max_priority
user_active user_count user_items user_span user_age user_last_count mean_count duty idle_hours
active count peak average mean_share burst streak runs fraction_active fraction_count
age span last_gap last_count prev_count active_gap hours behind latest active_mass
d3 d7 d14 d32""".split()
FEATURES += ["weekday_" + str(j) for j in range(7)]
for h in (2, 7, 21, 60, 180):
    FEATURES += [
        key + str(h)
        for key in (
            "activity",
            "volume",
            "days",
            "frequency",
            "presence",
            "mass",
            "share",
        )
    ]
FEATURES += ["popularity", "last_pop", "pop_age"]
for h in (2, 7, 60):
    FEATURES += [key + str(h) for key in ("audience", "new", "novelty", "intensity")]
FEATURES += ["trend2", "trend7", "growth2", "growth7"]
F = len(FEATURES)


class History:
    def __init__(self, n):
        lib = CDLL(str((ROOT / "memory.so").resolve()))
        lib.create.argtypes = [c_int]
        lib.create.restype = c_void_p
        lib.destroy.argtypes = [c_void_p]
        lib.destroy.restype = None
        lib.update.argtypes = [c_void_p, c_void_p, c_int, c_int]
        lib.rank_users.argtypes = [
            c_void_p,
            c_void_p,
            c_int,
            c_int,
            c_void_p,
            c_void_p,
            c_int,
        ]
        self.lib = lib
        self.obj = lib.create(n)

    def __del__(self):
        if hasattr(self, "obj"):
            self.lib.destroy(self.obj)

    def update(self, e, t):
        assert e.dtype == EDGE and e.ndim == 1 and e.flags.c_contiguous
        if self.lib.update(self.obj, e.ctypes.data, len(e), t):
            raise ValueError("invalid edge time, order or vocabulary")

    def rank(self, users, k, features=True):
        u = np.ascontiguousarray(users, dtype=np.uint16)
        ids = np.empty((len(u), k), np.uint16)
        x = np.empty((len(u), k, F), np.float32) if features else None
        if self.lib.rank_users(
            self.obj,
            u.ctypes.data,
            len(u),
            k,
            ids.ctypes.data,
            x.ctypes.data if features else None,
            F,
        ):
            raise ValueError("invalid candidate request")
        if features and not np.isfinite(x).all():
            raise ValueError("feature layout mismatch or nonfinite feature")
        return ids, x


def stream(stage="validation"):
    hist = History(len(np.load(ROOT / "ids.npz")["users"]))
    e = events()
    times = e["t"].copy()
    start = 0
    for d, t, split, block in batches(stage):
        stop = np.searchsorted(times, t, side="left")
        hist.update(e[start:stop], t)
        start = stop
        yield d, t, split, block, hist
