"""No downloads. Includes reference-generated activations and a real ACT-ViT update."""
import copy
from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

report = importlib.import_module("114_actvit_report")
s, p = report.search, report.p


def history():
    return [{"config": cfg, "runs": [dict(seed=i, epoch=1, val_auc=.6) for i in p.SEEDS]}
            for cfg in p.grid()]


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.preprocess = p.upstream()[2]

    def test_grouped_splits(self):
        pid = np.repeat(np.arange(120), 10)
        y = np.arange(len(pid)) % 2
        y[pid > 100] = 1
        m = dict(known=np.arange(120) <= 100, prompt_id=pid, label=y)
        for seed in p.depth.SEEDS:
            a, b, c = p.split(m, seed)
            self.assertFalse(set(pid[a]) & set(pid[b]))
            self.assertFalse(set(pid[c]) & set(pid[np.r_[a, b]]))
            self.assertTrue(set(range(101, 120)) <= set(pid[c]))

    def test_replay_against_generation(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from utils.generation_utils import extract_hidden_states
        torch.manual_seed(12)
        config = LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=2, eos_token_id=None, pad_token_id=0)
        model = LlamaForCausalLM(config).eval()
        with torch.inference_mode():
            sample = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=6, do_sample=False,
                                    return_dict_in_generate=True, output_hidden_states=True)
            gold = extract_hidden_states(sample)[1]
            result = model(sample.sequences, use_cache=False, output_hidden_states=True)
            actual = p.replay_states(result.hidden_states, 0, 3, 9)
        self.assertEqual(actual.shape[1], 5)
        torch.testing.assert_close(gold, actual, atol=2e-6, rtol=2e-5)

    def test_exact_padding_and_packing(self):
        ref = self.preprocess
        for layers in (29, 33):
            raw = [torch.randn(layers, n, 16) for n in (0, 1, 7, 63)]
            packed = torch.cat([p.pool_output(x, ref) for x in raw])
            offsets = p.project({"n_tokens": np.array([1, 2, 8, 64])})
            items = s.Batches(packed, offsets, "qt", "cpu")
            x, ids = items.get([3, 0, 2, 1])
            self.assertTrue(torch.all(ids == 2))
            for row, ix in enumerate([3, 0, 2, 1]):
                pad = ref.pad_activations_tensor(raw[ix], (layers//8+1)*8, 100, 0)
                expected = ref.patch_down_sample(pad, 8, 100, "max_pool").half()
                self.assertTrue(torch.equal(expected, x[row, :, :, :16]))
                self.assertFalse(x[row, :, :, 16:].count_nonzero())

    def test_training_step_matches_authors(self):
        # Disable only the upstream CLI, logging and cloud integrations at import.
        with patch.dict(sys.modules, {"wandb": MagicMock(), "utils.logger": MagicMock(),
                                      "utils.args": MagicMock()}):
            driver = importlib.import_module("foundation_main")
        self.assertEqual(Path(driver.__file__).resolve(), p.UPSTREAM / "foundation_main.py")
        cfg = p.grid()[1]
        torch.manual_seed(92)
        left = s.make_model(cfg, "cpu")
        right = copy.deepcopy(left)
        opt, cos = s.build_optimizer(left, cfg["weight_decay"], 9)
        from transformers import get_scheduler
        opt2 = torch.optim.AdamW(right.parameters(), lr=.001, weight_decay=cfg["weight_decay"])
        cos2 = get_scheduler("cosine", optimizer=opt2, num_warmup_steps=0, num_training_steps=9)
        x = torch.randn((2, 8, 100, 4096), dtype=torch.float16)
        y = torch.tensor([0, 1])
        names = ["Qwen2.5-7B-Instruct_truthfulqa"]*2
        torch.manual_seed(0)
        loss = s.train_batch(left, (x, torch.tensor([2, 2])), y, opt, cos)
        torch.manual_seed(0)
        val = driver.train_one_epoch(right, [(names, (x, y))], torch.nn.BCELoss(), opt2, cos2, "cpu")
        self.assertEqual(loss.item(), val[0])
        self.assertEqual(cos.get_last_lr(), cos2.get_last_lr())
        for a, b in zip(left.parameters(), right.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_selection_uses_best_run_then_every_seed(self):
        h = history()
        self.assertEqual(len(h), 24)
        self.assertEqual(len(set(tuple(r["config"].values()) for r in h)), 24)
        h[6]["runs"][0]["val_auc"] = .95
        for v in h[7]["runs"]:
            v["val_auc"] = .9
        self.assertEqual(s.winner(h), 6)
        with self.assertRaises(ValueError):
            s.selected_scores(h[:-1], [{}, {}, {}], None, None)
        h[6]["runs"].pop()
        with self.assertRaises(ValueError):
            s.winner(h)

    def test_search_resume(self):
        counter = []
        def fake_train(cfg, seed, *args):
            counter.append((cfg, seed))
            return {"seed": seed, "epoch": 9, "val_auc": .67}, {"seed": torch.tensor(seed)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(s, "train_seed", fake_train), \
                redirect_stdout(io.StringIO()):
            a = (None, None, None, None, Path(tmp))
            h, states = s.search(*a, {"version": 1})
            self.assertEqual(len(counter), 72)
            self.assertEqual(len(states), 3)
            self.assertEqual(s.search(*a, {"version": 1})[0], h)
            self.assertEqual(len(counter), 72)
            with self.assertRaises(ValueError):
                s.search(*a, {"version": 2})

    def test_paired_bootstrap(self):
        pid = np.repeat([0, 1, 2], [3, 3, 2])
        y = np.array([0, 0, 1, 0, 1, 1, 1, 1])
        risk = np.array([.1, .4, .4, .4, .2, .1, .9, .8])
        w = np.array([[1, 1, 1], [2, 0, 2], [0, 2, 0]])
        scores = report.draws(risk, y, pid, w)
        np.testing.assert_allclose(scores[0], [.375, .75, 0])
        np.testing.assert_allclose(scores[1], [.5, 1, 0])
        table = report.summary(dict(window=scores, all=scores, act=scores))
        self.assertEqual(table["within"]["window_minus_act"]["ci95"], [0., 0.])

    def test_complete_report_and_swapped_rows(self):
        pid = np.repeat(np.arange(160), 2)
        m = dict(prompt_id=pid, label=np.arange(len(pid)) % 2, known=np.ones(160, dtype=bool),
                 key=np.arange(len(pid)).astype(str), beam=np.tile([0, 1], 160), sha="fixture")
        trials = history()
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "OUT", Path(tmp)), \
                patch.object(p.inp, "source", return_value=m), patch.object(report, "BOOT", 50), \
                patch.object(p.depth, "part", side_effect=lambda c, s, *a: Path(tmp)/("%s_%s.npz" % (c,s))):
            for cell in p.CELLS:
                for seed in p.depth.SEEDS:
                    tr, val, te = p.split(m, seed)
                    vals = {k: m[k][te] for k in ("key", "label", "prompt_id", "beam")}
                    base = p.depth.part(cell, seed)
                    np.savez(base, row=te, meta=json.dumps(dict(cell=cell, seed=seed, sha=m["sha"])),
                             window_lotus_896_rf=vals["label"], all_lotus_896_rf=vals["label"], **vals)
                    stamp = dict(seed=seed, features=dict(cell=cell, seq=m["sha"], revision=p.REVISION,
                                 file="x"), reference=p.inp.sc.SHA(base), code=p.signature(),
                                 torch="x", sklearn="x", transformers="x")
                    meta = dict(history=trials, best=0, training_seeds=p.SEEDS, stamp=stamp)
                    path = p.OUT / cell / str(seed) / "scores.npz"
                    path.parent.mkdir(parents=True)
                    a = vals["label"]
                    fields = dict(meta=json.dumps(meta), risk=np.stack([a, a, 1-a]), row=te,
                                  train=tr, valid=val, **vals)
                    np.savez(path, **fields)
            with redirect_stdout(io.StringIO()):
                report.report()
            result = json.loads((p.OUT / "comparison.json").read_text())
            self.assertAlmostEqual(result["tables"]["overall"]["within"]["act"]["points"], 200/3)
            fields["key"] = fields["key"][::-1]
            np.savez(path, **fields)
            with self.assertRaises(ValueError):
                report.load_fit(cell, seed, m)


if __name__ == "__main__":
    unittest.main()
