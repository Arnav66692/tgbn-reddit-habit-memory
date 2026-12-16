"""Unit and regression checks without downloading or using any test labels."""

import unittest

import numpy as np

from feedback import FEATURES, Memory
from metric import checked_score, dense, official, ordered_hits
from prepare import DAY, LABEL, C, group_labels, schedule


def feedback(t, data):
    return np.array([(t, u, i, w) for u, i, w in data], dtype=LABEL)


class Checks(unittest.TestCase):
    def test_ties_and_formula(self):
        y = np.zeros((3, C), np.float32)
        y[:, [0, 3]] = [0.75, 0.25]
        y[1, :] = 0
        order = np.tile(np.arange(16), (3, 1))
        self.assertLess(checked_score(y, order), 2 / 3)
        self.assertAlmostEqual(checked_score(y, order), ordered_hits(y, order).mean())
        tie = dense(order)
        tie[:, 3] = tie[:, 0]
        self.assertGreater(official(y, tie), 0)
        self.assertAlmostEqual(
            official(y, tie),
            2 / 3 * 0.5 * (1 + 1 / np.log2(3)) / (0.75 + 0.25 / np.log2(3)),
        )

    def test_batch_schedule(self):
        # The first 200-edge chunk ends exactly at a query: strict > defers it.
        edges = np.repeat([10, 20, 30, 40, 50], 200)
        self.assertEqual(
            list(schedule(edges, [200, 400, 400], [10, 20, 30, 40])), [0, 2, 4]
        )

    def test_group_order(self):
        block = feedback(DAY, [(6, 2, 0.5), (3, 0, 1), (6, 0, 0.5)])
        users, y = group_labels(block)
        np.testing.assert_array_equal(users, [6, 3])
        np.testing.assert_array_equal(y[:, 0], [0.5, 1])

    def test_causal_feedback(self):
        m1, m2 = Memory(4), Memory(4)
        common = feedback(DAY, [(1, 7, 0.9), (1, 9, 0.1), (2, 5, 1)])
        for m in (m1, m2):
            m.observe(common, DAY)
        # Prefix invariance even when the batch is queried in a different order.
        ids, x = m1.rank([1, 2], 16, 2 * DAY)
        ids2, x2 = m2.rank([2, 1], 16, 2 * DAY)
        np.testing.assert_array_equal(ids, ids2[::-1])
        np.testing.assert_array_equal(x, x2[::-1])
        self.assertEqual(ids[0, 0], 7)
        self.assertEqual(ids[1, 0], 5)
        self.assertAlmostEqual(x[0, 0, FEATURES.index("ema")], 0.9)
        with self.assertRaises(ValueError):
            m1.rank([1], 16, DAY)
        with self.assertRaises(ValueError):
            m1.observe(common, DAY)
        with self.assertRaises(ValueError):
            m1.observe(common, 2 * DAY)
        m1.observe(feedback(2 * DAY, [(1, 9, 1)]), 2 * DAY)
        m2.observe(feedback(2 * DAY, [(1, 7, 1)]), 2 * DAY)
        self.assertFalse(
            np.array_equal(m1.rank([1], 16, 3 * DAY)[1], m2.rank([1], 16, 3 * DAY)[1])
        )

    def test_cold_and_weekly(self):
        m = Memory(4)
        ids, x = m.rank([0], 16, DAY)
        self.assertEqual(len(np.unique(ids)), 16)
        self.assertTrue(np.isfinite(x).all())
        for j in range(1, 8):
            m.observe(feedback(j * DAY, [(1 if j == 1 else 2, 2, 1)]), j * DAY)
        ids, x = m.rank([1, 3], 16, 8 * DAY)
        self.assertEqual(ids[1, 0], 2)
        self.assertEqual(x[0, 0, FEATURES.index("lag7")], 1)
        self.assertEqual(x[0, 0, FEATURES.index("weekly_hits")], 1)

    def test_dense_retrieval(self):
        """Compare sparse retrieval with a direct sum over all 698 destinations."""
        rng = np.random.default_rng(71)
        n = 6
        history = np.zeros((39, n, C))
        memory = Memory(n)
        for d, todays in enumerate(history):
            block = []
            for u in range(n - 1):
                if (d + u) % 4 == 0:
                    continue
                chosen = rng.choice(67, size=3, replace=False)
                shares = rng.dirichlet([1.0, 1.0, 1.0]).astype("f4")
                todays[u, chosen] = shares
                block.extend((u, int(i), float(y)) for i, y in zip(chosen, shares))
            memory.observe(feedback((d + 1) * DAY, block), (d + 1) * DAY)
        ids, x = memory.rank(np.arange(n), 16, 40 * DAY)
        elapsed = np.arange(len(history) - 1, -1, -1)[:, None, None]
        pop = (history * 2.0 ** (-elapsed / 5)).sum(axis=(0, 1))
        scores = np.broadcast_to(0.09 * pop / pop.sum(), (n, C)).copy()
        terms = 0.68 * history + 0.22 * np.sqrt(history) + 0.10 * (history > 0)
        for h, w in zip([1.5, 5, 14, 42, 126], [0.22, 0.30, 0.26, 0.15, 0.07]):
            decay = 2.0 ** (-elapsed / h)
            active = ((history.sum(2, keepdims=True) > 0) * decay).sum(0)
            scores += w * (terms * decay).sum(0) / (active + 0.25)
        ordered = np.argsort(-scores, axis=1, kind="stable")[:, :16]
        np.testing.assert_array_equal(ids, ordered)
        np.testing.assert_allclose(
            x[:, :, FEATURES.index("priority")],
            np.take_along_axis(scores, ordered, axis=1),
            rtol=3e-6,
            atol=2e-7,
        )

    def test_collaboration_and_inactivity(self):
        m = Memory(4)
        m.observe(feedback(DAY, [(1, 3, 0.6), (2, 8, 1), (1, 8, 0.4)]), DAY)
        ids, x = m.rank([1], 16, 2 * DAY)
        j = list(ids[0]).index(8)
        self.assertAlmostEqual(x[0, j, FEATURES.index("co_best")], 0.4 / 21)
        for d in range(2, 36):
            m.observe(feedback(d * DAY, [(2, 2, 1)]), d * DAY)
        ids, x = m.rank([1], 16, 36 * DAY)
        j = list(ids[0]).index(8)
        self.assertEqual(x[0, j, FEATURES.index("d32")], 0)
        self.assertAlmostEqual(x[0, j, FEATURES.index("ema")], 0.4)
        self.assertEqual(x[0, j, FEATURES.index("age")], 34)

    def test_invalid_feedback(self):
        for bad in [[(1, 700, 1)], [(1, 2, -1)], [(1, 2, 1), (1, 2, 1)]]:
            with self.assertRaises(ValueError):
                Memory(3).observe(feedback(DAY, bad), DAY)


if __name__ == "__main__":
    unittest.main(verbosity=2)
