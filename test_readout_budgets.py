"""Synthetic checks. No generator, network, or cluster input required."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

report = importlib.import_module("131_readout_report")
r = report.run


class ReadoutTests(unittest.TestCase):
    def test_grid_and_tasks(self):
        self.assertEqual(len(set(r.TASKS)), 30)
        self.assertEqual(r.TASKS[0], ("qy", 42))
        self.assertEqual(r.WIDTHS, (320, 320, 256))
        self.assertEqual(r.choose_c(np.array([.4, .8, .8])), 1)

    def test_question_boundaries(self):
        man = dict(prompt_id=np.repeat(np.arange(5), 10), label=np.arange(50) % 2)
        tr, va, te = np.split(np.arange(50), [20, 30])
        r.validate_partition(man, tr, va, te, np.r_[tr, va])
        with self.assertRaises(ValueError):
            r.validate_partition(man, tr[:-1], np.r_[19, va], te, np.r_[tr, va])
        with self.assertRaises(ValueError):
            r.validate_partition(man, tr, va, te[:-1], np.r_[tr, va])

    def test_features_and_arms(self):
        rng = np.random.default_rng(25)
        raw = {k: rng.normal(size=(50, 8 - int(k.startswith("v")), 336)).astype(np.float16)
               for k in ("core", "q95", "q05", "v95", "v05")}
        tr, va, te = np.split(np.arange(50), [30, 40])
        z = r.features(raw, tr, 42)
        ref = r.scar.project_all_block(raw, tr, 42)
        np.testing.assert_allclose(z["tucker"], ref, atol=1e-6)
        self.assertEqual(z["avg"].shape, (50, 1680))
        self.assertEqual(z["rp"].shape, (50, 896))
        # Changing held-out features cannot alter fitting or validation features.
        for stream in raw.values():
            stream[te] = 5000.
        altered = r.features(raw, tr, 42)
        for name in z:
            np.testing.assert_allclose(z[name][:40], altered[name][:40], atol=1e-6)
        y = np.arange(50) % 2
        out, pars, k = r.detectors(z, tr, va, te, y[tr], y[va], np.zeros(10), 42,
                                   trees=4, grid=(.1, 1.))
        self.assertEqual(k["avg_rf_fraction"], int(1680 * 29 / 896))
        self.assertEqual(k["avg_rf_count"], 29)
        self.assertEqual(set(out), set(r.ARMS))
        # Deliberately reverse validation grades. The fixed arm must be invariant.
        for rep in pars:
            _, fixed, _ = r.linear(z[rep], y[tr], 1-y[va], np.zeros(10), tr, va, te,
                                    42, grid=(.1, 1.))
            np.testing.assert_allclose(out[rep+"_fixed"], fixed, atol=1e-9)

    def test_metrics(self):
        y = np.r_[0, np.ones(9), np.zeros(5), np.ones(5), np.ones(10), np.zeros(10)]
        pid = np.repeat(np.arange(4), 10)
        risk = np.r_[np.zeros(10), y[10:]]
        weights = np.array([[1., 1., 1., 1.], [2., 0., 1., 0.]])
        a = report.draws({"risk": risk}, y, pid, weights)["risk"] / 100
        np.testing.assert_allclose(a[:, 0], [29.5/34, .75, .55, .525, 1., .75])
        np.testing.assert_allclose(a[:, 1], [.5, .5, .1, .2/3, 1., 2/3])
        with self.assertRaises(ValueError):
            report.draws({"risk": risk}, y, pid[::-1].copy()[np.roll(np.arange(40), 1)], weights)

    def test_resume_protection_and_audit(self):
        pid = np.repeat(np.arange(5), 10)
        y = np.arange(50) % 2
        man = dict(prompt_id=pid, label=y, key=np.arange(50), beam=np.arange(50)%10, sha="seq")
        tr, va, te = np.split(np.arange(50), [20, 30])
        meta = dict(cell="qt", seed=42, budget=100, inputs={}, seq="seq", matched="abc",
                    code=r.SHA(r.__file__), tuning={}, n_mixed_validation=1)
        scores = {k: y[te] * 1. for k in r.ARMS}
        with tempfile.TemporaryDirectory() as tmp:
            path = r.path_for(Path(tmp), "qt", 42, 100)
            act = np.array([y[te], 1-y[te], y[te]])
            r.inp.sc.save_new(path, meta=json.dumps(meta), row=te, fit=tr, valid=va,
                              archive_rf=y[te], act_risk=act, **scores,
                              **{k:man[k][te] for k in r.IDENTITY[1:]})
            with self.assertRaises(FileExistsError):
                r.inp.sc.save_new(path, row=te)
            sd, _ = report.audit(path, man, (tr, va, y[te], act), ("qt",42,100), te,
                                 np.ones((5,5)), {}, {"matched":"abc"})
            np.testing.assert_allclose(sd["interaction"], 0.)
            self.assertAlmostEqual(sd["act"][0,0], 200/3)


if __name__ == "__main__":
    unittest.main()
