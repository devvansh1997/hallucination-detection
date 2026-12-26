import importlib
import unittest

import numpy as np

m = importlib.import_module("136_strengthen_report")


class ReportTests(unittest.TestCase):
    def test_shared_refit_draws(self):
        shape = (len(m.r.METRICS), m.r.BOOT+1)
        draws = {}
        for i in range(m.refit.REPS):
            draws["lotus"+str(i)] = np.full(shape, 10.+i)
            draws["avg_rf"+str(i)] = np.full(shape, 3.+i)
        for j in range(3):
            draws["act"+str(j)] = np.full(shape, float(j*j))
        out = m.mix_reps(draws, np.random.default_rng(134))
        np.testing.assert_allclose(out["lotus_joint"]-out["avg_rf_joint"], 7.)
        np.testing.assert_allclose(out["lotus_joint"][:, 0], 12.)
        np.testing.assert_allclose(out["act"], 5./3.)
        self.assertGreater(out["lotus_joint"][0].std(), 0.)

    def test_opposite_directions_do_not_cancel_absolute_gap(self):
        ks = ("aligned - proxy", "aligned - in_model", "proxy - in_model")
        draws = {cell: {k: np.full((6, 21), x) for k in ks}
                 for cell, x in (("lqy", -5.), ("qly", 5.))}
        table, extra = m.aggregate(draws, dict(group=list(draws)), True)
        self.assertEqual(table["group"][ks[0]]["within"]["points"], 0.)
        self.assertEqual(extra["group"][ks[0]]["mean_absolute"], 5.)


if __name__ == "__main__":
    unittest.main()
