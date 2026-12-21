"""Small CPU checks for scripts 109 through 111. No model downloads."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

fit = importlib.import_module("110_lotus_depth_fit")
inp = fit.inp
old = importlib.import_module("64_window_sweep")
report = importlib.import_module("111_lotus_depth_report")


def example():
    rng = np.random.default_rng(3)
    p = np.repeat(np.arange(36), 4)
    y = np.tile([0, 1, 0, 1], 36)
    y[p >= 32] = 1
    man = dict(prompt_id=p, label=y, beam=np.tile(np.arange(4), 36),
               key=np.arange(len(p)).astype(str), known=np.arange(36) < 32)
    raw = {k: rng.normal(size=(len(p), 28-int(k.startswith("v")), 64)).astype(np.float16)
           for k in ("core", "q95", "q05", "v95", "v05")}
    return raw, man


class DepthTests(unittest.TestCase):
    def test_bootstrap(self):
        _, m = example()
        pid, y = m["prompt_id"], m["label"]
        s = np.random.default_rng(8).integers(0, 5, len(y)).astype(float)
        w = report.weights("t", 36, 20)
        actual = report.draws(s, y, pid, w)
        for j, counts in enumerate(w):
            # Explicit resampling, including ties and repeated question IDs.
            ix = np.concatenate([np.flatnonzero(pid == i) for i in np.repeat(np.arange(36), counts)])
            ref = fit.metrics(s[ix], y[ix], pid)
            np.testing.assert_allclose(actual[:, j], [ref[k] for k in report.METRICS])
        sample = {k: actual.copy() for k in fit.expected_arms()}
        sample["all_lotus_896_rf"][0] += .02
        sample["window_lotus_896_rf"][0] += .03
        row = report.contrasts(sample)["896_rf_pooled"]
        self.assertAlmostEqual(row["interaction"]["points"], -1.)
        self.assertAlmostEqual(row["all_gap"]["points"], 2.)

    def test_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, m = example()
            r = np.arange(len(m["label"]))[::-1]
            fields = dict(prompt_id=m["prompt_id"][r], label=m["label"][r], beam_row=r)
            path = Path(tmp) / "fake.npz"
            for split in (True, False):
                np.savez(path, **fields, **{k: a[r] for k, a in raw.items() if not (split and k.startswith("v"))})
                if split:
                    np.savez(Path(tmp)/"fake_velocity.npz", **fields, v95=raw["v95"][r], v05=raw["v05"][r])
                paths = inp.paths(path)
                back = inp.read_features(paths, m)
                for k in raw:
                    np.testing.assert_array_equal(raw[k], back[k])
                with self.assertRaises(ValueError):
                    inp.read_features(paths, dict(m, label=1-m["label"]))
            raw["core"][0, 0, 0] = np.inf
            np.savez(path, **fields, **raw)
            with self.assertRaises(ValueError):
                inp.read_features([path], m)

    def test_pipeline_and_train_only(self):
        raw, m = example()
        tr, te = fit.split(m, 42)
        self.assertFalse(np.intersect1d(m["prompt_id"][tr], m["prompt_id"][te]).size)
        self.assertTrue((m["prompt_id"][tr] < 32).all())
        spec = [(key, rl, 4) for key, rl, _ in fit.SPEC]
        z = fit.bases(raw, tr, 42, ranks=(2, 4), log=lambda *x: None)
        for name, arm in (("lotus", "hosvd"), ("pca", "flat_pca")):
            ref = fit.s61.build(arm, old.window_feats(raw, 16), spec, tr, 42)
            np.testing.assert_allclose(z["window", name, 4], ref, rtol=1e-4, atol=1e-4)
        for key in raw:
            raw[key][te] = 999
            raw[key][:, 0] = -999
        after = fit.bases(raw, tr, 42, ranks=(2, 4), log=lambda *x: None)
        for k in z:
            np.testing.assert_allclose(z[k][tr], after[k][tr], atol=1e-5)
            self.assertEqual(z[k].shape[1], 14*k[2])

    def test_fit(self):
        raw, m = example()
        data, meta = fit.fit_split(raw, m, 42, (1, 2, 4), [1e-4, 1e-2], log=lambda *x: None)
        json.dumps(meta, allow_nan=False)
        self.assertEqual(len(meta["metrics"]), 24)
        self.assertEqual(len(meta["parameters"]), 12)
        for name in fit.expected_arms((1, 2, 4)):
            self.assertTrue(np.isfinite(data[name]).all())
            self.assertEqual(data[name].shape, data["label"].shape)
        self.assertEqual(meta["fit_checks"], 52)


if __name__ == "__main__":
    unittest.main()
