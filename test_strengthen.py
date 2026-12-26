"""Small, offline tests for the follow-up analyses."""
import importlib
import unittest
from unittest.mock import patch

import numpy as np

b = importlib.import_module("133_strengthen_fusion")
refit = importlib.import_module("134_strengthen_refits")


def data(n=60, d=70, seed=8):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=(n, 7-int(k.startswith("v")), d)).astype(np.float16)
            for k in ("core", "q05", "q95", "v05", "v95")}


class FitTests(unittest.TestCase):
    def test_fold_isolation(self):
        y = np.arange(60) % 2
        pid = np.arange(60)//2
        raw = data(d=4)
        ids = b.fold_ids(pid)
        with patch.object(b.s99, "H_GRID", [1.e-4, .1]):
            p, nested, pars = b.avg_oof(raw, y, pid, 42, b.s99.Ledger())
            y[ids == 0] = 1-y[ids == 0]
            alt, _, other = b.avg_oof(raw, y, pid, 42, b.s99.Ledger())
        self.assertTrue(np.array_equal(p[ids == 0], alt[ids == 0]))
        self.assertEqual(pars[0], other[0])
        for i in range(3):
            self.assertTrue(np.array_equal(nested[i] < 0, ids == i))
            self.assertEqual(set(nested[i]), {-1, 0, 1, 2})

    def test_reuse(self):
        rng = np.random.default_rng(233)
        a, c = [{k: rng.normal(size=n) for k in ("B", "AVG", "LOTUS")} for n in (50, 10)]
        y = np.arange(50) % 2
        scores, pars = b.combinations(a, c, y)
        for k in ("LOTUS", "AVG"):
            old, _ = b.old.fit_two_score_fixed(a["B"], a[k], y, c["B"], c[k], 1.)
            np.testing.assert_allclose(scores["B_"+k], old)
        self.assertEqual(len(pars["B_AVG_LOTUS"]["coef"]), 4)

    def test_randomness(self):
        ids = [tuple(x) for c, s in b.TASKS for x in refit.rng_plan(c, s)]
        self.assertEqual(len(set(ids)), 225)
        self.assertEqual(len(set(b.TASKS)), 45)
        inner = b.depth.s26.fit_eval
        raw = data(n=48)
        train, test = np.arange(32), np.arange(32, 48)
        y = np.arange(len(train)) % 2
        seeds = refit.rng_plan("qy", 42)[:2]
        with patch.object(b.depth.s26, 'fit_eval', side_effect=lambda m, x, y, t, s: t[:, 0]):
            out = refit.refits(raw, train, test, y, seeds)
            for j, (seed, _) in enumerate(seeds):
                z = b.old.project_all_block(raw, train, seed)
                np.testing.assert_allclose(z[test, 0], out["lotus"][j])
            np.testing.assert_allclose(out["avg_rf"][0], b.avg.depth_avg_features(raw, train)[test, 0])
        self.assertIs(b.depth.s26.fit_eval, inner)

    def test_misaligned_labels(self):
        with self.assertRaises(ValueError):
            b.same({"label": [1, 0]}, {"label": [0, 1]})


if __name__ == "__main__":
    unittest.main()
