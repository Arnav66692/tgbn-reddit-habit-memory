"""Predict-then-observe interface for the TGB label-history setting."""

from ctypes import CDLL, c_int, c_void_p

import numpy as np

from prepare import LABEL, ROOT, batches

FEATURES = """priority rank relative max_priority
user_active user_labels user_items user_span user_age user_last_size mean_size duty
active sum peak mean_share burst streak runs fraction_active fraction_mass
age span last_gap latest previous active_gap short long ema
d3 d7 d14 d32 lag7 weekly_hits weekday_count weekday_mass weekday_rate weekday_share""".split()
for h in ("1p5", "5", "14", "42", "126"):
    FEATURES += [
        key + h
        for key in (
            "activity",
            "variety",
            "days",
            "volume",
            "presence",
            "root",
            "share",
        )
    ]
FEATURES += ["popularity", "last_pop", "pop_age"]
for h in ("1p5", "5", "42"):
    FEATURES += [key + h for key in ("audience", "new", "novelty", "intensity")]
FEATURES += ["trend_short", "trend_long", "growth_short", "growth_long"]
FEATURES += """co_mean co_inverse co_best co_last co_lift
adoption_density run_length scaled_age last_present two_back
spike5 spike42 mass_trend_short mass_trend_long""".split()
F = len(FEATURES)


class Memory:
    def __init__(self, n):
        lib = CDLL(str((ROOT / "habits.so").resolve()))
        lib.create.argtypes = [c_int]
        lib.create.restype = c_void_p
        lib.destroy.argtypes = [c_void_p]
        lib.destroy.restype = None
        lib.observe.argtypes = [c_void_p, c_void_p, c_int, c_int]
        lib.rank_users.argtypes = [
            c_void_p,
            c_int,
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

    def observe(self, block, t):
        assert block.dtype == LABEL and block.ndim == 1 and block.flags.c_contiguous
        if self.lib.observe(self.obj, block.ctypes.data, len(block), t):
            raise ValueError(
                "invalid feedback timestamp, index, duplicate or relevance"
            )

    def rank(self, users, k, t):
        u = np.ascontiguousarray(users, dtype=np.uint16)
        ids = np.empty((len(u), k), np.uint16)
        x = np.empty((len(u), k, F), np.float32)
        if self.lib.rank_users(
            self.obj, t, u.ctypes.data, len(u), k, ids.ctypes.data, x.ctypes.data, F
        ):
            raise ValueError("invalid query time or vocabulary")
        if not np.isfinite(x).all():
            raise ValueError("invalid features")
        return ids, x


def feedback_stream(stage="validation"):
    memory = Memory(len(np.load(ROOT / "ids.npz")["users"]))
    for day, t, split, block in batches(stage):
        yield day, t, split, block, memory
        # Python resumes here only after the caller has finished this timestamp.
        memory.observe(block, t)
