"""
94_answer_nll.py -- mean negative log-likelihood of every stored short-QA answer (GPU, minutes).

WHY. The agreed plan needs the answer's likelihood as a shortcut baseline, inside the joint text
baseline, and to match pairs. For GSM8K it was stored with the token states (nll.npy). For TruthfulQA
and TyDiQA-GP it never was: 56 computes it for the Perplexity row and keeps only the averages. This
script keeps one number per answer. It changes nothing that exists.

HOW. 56's bundle (the pinned generations, same labels and question ids) and methods/perplexity.py's
own teacher-forced forward pass, so the values are the ones behind the Perplexity row.

WRITES <data_dir>/<model>/<dataset>_answer_nll.npz, about 100 KB:
    nll (N,)        mean NLL of the generated tokens, higher = more surprising; NaN for an empty answer
    n_tokens (N,)   generated tokens counted
    prompt_id, label (N,)   copied from the sequences file, so readers can check the rows line up
It is written to a temporary name and renamed, so a killed job never leaves a half file.

  python 94_answer_nll.py --self-test
  python 94_answer_nll.py --dataset tydiqa_gp --model_folder qwen-2.5-7b-instruct
"""

import argparse
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def out_path(data_dir, model_folder, dataset):
    return os.path.join(data_dir, model_folder, "%s_answer_nll.npz" % dataset)


def load_answer_nll(data_dir, model_folder, dataset, pid):
    """(nll, n_tokens) in the feature file's row order, or None when the file does not exist. Refuses
    when its question ids do not match pid."""
    p = out_path(data_dir, model_folder, dataset)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=False)
    if not np.array_equal(d["prompt_id"].astype(np.int64), np.asarray(pid, dtype=np.int64)):
        raise SystemExit("%s holds different question ids from the feature file; refusing to use it" % p)
    return d["nll"].astype(np.float64), d["n_tokens"].astype(np.int64)


def save_nll(path, nll, n_tokens, prompt_id, label, model_id):
    tmp = path + ".tmp.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(tmp, nll=np.asarray(nll, dtype=np.float64),
                        n_tokens=np.asarray(n_tokens, dtype=np.int64),
                        prompt_id=np.asarray(prompt_id, dtype=np.int64),
                        label=np.asarray(label, dtype=np.int64), model_id=np.array(str(model_id)))
    os.replace(tmp, path)


def summary_line(c, nll, label, prompt_id):
    """Pooled and within-question AUROC of the NLL alone, so the file can be checked against the
    Perplexity row of the paper. Higher NLL = more suspicious."""
    f = np.isfinite(nll)
    w = c["within_prompt_auroc"](nll[f], label[f], prompt_id[f])
    return "pooled AUROC %.4f | within question %.4f (%d pairs) | %d of %d answers scored" % (
        c["pooled_auroc"](nll[f], label[f]), w["within_prompt_auroc"], w["n_pairs"], int(f.sum()), len(nll))


def run(dataset, model_folder, data_dir, device, dtype, force):
    import methods.base as B
    path = out_path(data_dir, model_folder, dataset)
    if os.path.exists(path) and not force:
        d = np.load(path, allow_pickle=False)
        print("  SKIP: %s exists with %d answers (use --force to redo)" % (path, len(d["nll"])))
        return
    s56 = _load("s56", "56_run_method.py")
    from methods.perplexity import nll_per_beam
    t0 = time.time()
    data = s56.load_bundle(dataset, model_folder, data_dir, device, dtype)
    print("  %r" % data, flush=True)
    nll, ntok = nll_per_beam(data)
    if not np.isfinite(nll).any():
        raise SystemExit("every NLL is NaN")
    save_nll(path, nll, ntok, data.prompt_id, data.labels, data.model_id)
    print("  " + summary_line(B.canonical(), nll, data.labels, data.prompt_id), flush=True)
    print("  wrote %s (%d answers, %.0f s)" % (path, len(nll), time.time() - t0), flush=True)


def self_test():
    import tempfile
    import methods.base as B
    c = B.canonical()
    rng = np.random.default_rng(0)
    root = tempfile.mkdtemp()
    pid = np.repeat(np.arange(20), 10)
    y = (rng.uniform(size=200) < 0.5).astype(int)
    nll = 1.0 + 0.5 * y + 0.3 * rng.standard_normal(200)
    nll[3] = np.nan                                         # an empty answer
    ntok = rng.integers(1, 30, size=200)
    p = out_path(root, "m", "ds")
    save_nll(p, nll, ntok, pid, y, "some/model")
    assert os.path.exists(p) and not os.path.exists(p + ".tmp.npz")
    got = load_answer_nll(root, "m", "ds", pid)
    assert np.allclose(got[0], nll, equal_nan=True) and np.array_equal(got[1], ntok)
    assert load_answer_nll(root, "m", "missing", pid) is None
    try:
        load_answer_nll(root, "m", "ds", pid[::-1])
        raise AssertionError("misaligned rows were accepted")
    except SystemExit:
        pass
    line = summary_line(c, nll, y, pid)
    assert "199 of 200" in line and float(line.split("pooled AUROC ")[1][:6]) > 0.7, line
    print("  [PASS] per-answer NLL is written atomically, read back exactly and refuses other question ids")
    print("  [PASS] the summary line scores the NLL alone: " + line)
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--model_folder")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if not a.dataset or not a.model_folder:
        raise SystemExit("--dataset and --model_folder are required (or --self-test)")
    data_dir = a.data_dir
    if not data_dir:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    run(a.dataset, a.model_folder, data_dir, a.device, a.dtype, a.force)


if __name__ == "__main__":
    main()
