import importlib
import unittest
from unittest.mock import patch

import numpy as np

t = importlib.import_module("135_strengthen_transfer")


class TransferTests(unittest.TestCase):
    def test_no_target_labels(self):
        pid = np.repeat(np.arange(100), 10)
        s = dict(prompt_id=pid, known=np.arange(100) % 3 != 0)
        train, cal, test = t.partition(s, dict(prompt_id=pid), 42, "blind")
        self.assertEqual((len(cal), len(test)), (750, 250))
        self.assertTrue(s["known"][pid[train]].all())
        self.assertFalse(set(pid[test]) & (set(pid[train]) | set(pid[cal])))
        changed = dict(prompt_id=pid, label=np.ones_like(pid), known=np.zeros(100, bool))
        alt = t.partition(s, changed, 42, "blind")
        np.testing.assert_array_equal(alt[0], train)
        np.testing.assert_array_equal(alt[1], cal)
        self.assertEqual(len(set(t.TASKS)), 60)
        with self.assertRaises(ValueError):
            t.blind_partition(pid, s["known"], pid[10:], 42)

    def test_ridge_and_rotations(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(160, 8))
        b = rng.normal(size=8)
        y = x @ np.linalg.qr(rng.normal(size=(8, 8)))[0] + b
        pid = np.repeat(np.arange(16), 10)
        yt, config = t.ridge_cv(x[:120], y[:120], pid[:120], x[120:])
        old = t.prior.fit_alignment(x[:120], y[:120], pid[:120], 42)
        np.testing.assert_allclose(yt, t.prior.ridge_predict(old, x[120:]), atol=1e-8)
        np.testing.assert_allclose(config["cv"], np.array(old["cv_curve"])[:, 1])
        _, mapped = t.alternatives(x[:120], y[:120], x[120:])
        np.testing.assert_allclose(mapped, y[120:], atol=1e-8)
        flipped, _ = t.alternatives(x[:120], -2*x[:120]+b, x[120:])
        np.testing.assert_allclose(flipped, -2*x[120:]+b, atol=1e-8)

    def test_heldout_cross_reads_do_not_train_students(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(180, 12))
        xs = z + rng.normal(size=z.shape)
        tr, te = np.arange(120), np.arange(120, 180)
        pid = np.arange(180)//10
        y = np.arange(120) % 2
        with patch.object(t.depth.s26, "fit_eval", side_effect=lambda m, x, y, r, s: r[:, 1]):
            ref, _ = t.transfer(z[tr], y, xs, z, tr, te, pid, 2)
            xs[te] += 1000
            alt, _ = t.transfer(z[tr], y, xs, z, tr, te, pid, 2)
            for name in ref.keys() - {"proxy"}:
                np.testing.assert_allclose(ref[name], alt[name])
            self.assertFalse(np.array_equal(ref["proxy"], alt["proxy"]))
            with self.assertRaises(ValueError):
                t.transfer(z[tr], y, xs, z, tr, tr, pid, 2)


if __name__ == "__main__":
    unittest.main()
