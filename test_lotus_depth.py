"""Small CPU checks for scripts 109 through 111. No model downloads."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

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
    def test_nq_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "jobs").mkdir()
            with patch.object(inp, "OUT", root), patch.object(inp, "EXTRA", root):
                for cell in inp.NQ:
                    m, ds = inp.names(cell)
                    path = inp.main_path(root, cell)
                    path.parent.mkdir()
                    path.touch()
                    marker = root / "jobs" / ("ld-x-%s_123.status" % cell)
                    marker.write_text("0")
                    meta = dict(sequence_sha256=inp.FROZEN[m + "/" + ds + "_sequences_v1.pt"],
                                extraction_sha256=inp.sc.SHA(Path(inp.pool.__file__)),
                                model_folder=m, dataset=ds, n_beams=36100,
                                n_empty_completions=0, nonfinite_entries={"core": 0})
                    path.with_suffix(".json").write_text(json.dumps(meta))
                    inp.wait_newton(cell, 123)
                    meta["sequence_sha256"] = "wrong"
                    path.with_suffix(".json").write_text(json.dumps(meta))
                    with self.assertRaisesRegex(ValueError, "invalid NQ extraction metadata"):
                        inp.wait_newton(cell, 123)
                    marker.write_text("1")
                    with self.assertRaisesRegex(ValueError, "Newton failed"):
                        inp.wait_newton(cell, 123)

    def test_nq_stages(self):
        stages = {}
        for stage, count in (("extract", 2), ("fit", 33), ("nq-extract", 3), ("nq-fit", 19)):
            lines = subprocess.check_output(["bash", "submit_lotus_depth.sh", stage],
                                            env=dict(os.environ, DRY="1"), text=True).splitlines()
            self.assertEqual(len(lines), count)
            stages[stage] = lines
        for i, cell in enumerate(inp.NQ):
            x = stages["nq-extract"][i]
            self.assertIn("109_lotus_depth_inputs.py extract " + cell, x)
            self.assertIn("--gres=gpu:1", x)
            self.assertIn("--mem=90G", x)
            chunk = stages["nq-fit"][6*i:6*i+6]
            self.assertIn(" wait " + cell + " --job ", chunk[0])
            for j, seed in enumerate(fit.SEEDS):
                self.assertIn("110_lotus_depth_fit.py %s %d" % (cell, seed), chunk[j+1])
                self.assertIn("--dependency=afterok:%d " % (1001+6*i+int(j > 0)), chunk[j+1])
                self.assertIn(":%d" % (1002+6*i+j), stages["nq-fit"][-1])
        self.assertTrue(stages["nq-fit"][-1].endswith("111_lotus_depth_report.py --nq-open"))

    def test_nq_report_is_separate(self):
        _, m = example()
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            sample = {k: np.full((3, 12), .5) for k in fit.expected_arms()}
            with patch.object(inp, "OUT", out), patch.object(inp, "source", return_value=m), \
                    patch.object(report, "cell_results", return_value=sample), \
                    patch.object(fit, "part", side_effect=lambda c, s: out / (c+str(s))):
                for cell in inp.NQ:
                    for seed in fit.SEEDS:
                        fit.part(cell, seed).touch()
                report.report(nq=True)
                summary = json.loads((out / "nq_summary.json").read_text())
                self.assertEqual(set(summary["tables"]), {"qn", "ln", "fn", "overall"})
                self.assertFalse((out / "summary.json").exists())
                fit.part("fn", 42).unlink()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    report.report(nq=True)
                partial = json.loads((out / "nq_partial.json").read_text())
                self.assertEqual(partial["missing"], {"fn": [42]})
                self.assertNotIn("overall", partial["tables"])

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
