"""
91_within_question.py -- two plain questions on stored features, CPU only.

QUESTION 1 (why does logistic regression on the Tucker-2 core lose to flat PCA?).
  The core with logistic regression scores 3-9 points below flat PCA with logistic regression,
  while the two tie under a forest. Two candidate causes:
    rank      a linear readout of the core can only use r_L layer directions per block (5, 5, 4).
              If this is the cause, giving the core every layer direction (9, 9, 8) closes the gap.
    scaling   standardising the core blows up its near-empty tail coordinates. If this is the
              cause, dropping the standardisation closes the gap.
  Arms: core_lr (as reported), core_lr_noscale, core_lr_alllayers (r_L = 9, 9, 8; wider).

QUESTION 2 (does training on answers to the same question beat training on pooled answers?).
  A pooled loss can win by recognising easy questions. Training on pairs of answers to the same
  question removes that option. Same features (flat PCA, 896), same split, only the loss changes.
  Arms: flat_lr (pointwise, as reported), flat_pairwise (logistic loss on within-question
  differences, no intercept), flat_direction (no fitting: the average within-question
  wrong-minus-right difference on the training questions).

GSM8K (--math). The same three question-2 arms on each answer's mean token state, plus answer
length and answer NLL, over 78's five folds of whole questions.

Every number is AUROC, pooled and within question (pairs of answers to the same question). The
question-2 contrast also gets a question-bootstrap interval for pairwise minus pointwise.

Usage:
  python 91_within_question.py --self-test
  python 91_within_question.py --dataset tydiqa_gp --model_folder qwen-2.5-7b-instruct
  python 91_within_question.py --math --model_folder qwen-2.5-7b-instruct
"""

import argparse
import importlib.util
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "results", "within_question")
CONDITION = "triple_concat"
N_BOOT = 2000

QA_ARMS = ("core_lr", "core_lr_noscale", "core_lr_alllayers",
           "flat_lr", "flat_pairwise", "flat_direction")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def mods():
    if not _mods:
        _mods["s61"] = _load("s61", "61_flatten_control.py")
        _mods["s78"] = _load("s78", "78_math_same_question.py")
    return _mods


# ---------------------------------------------------------------------------------------------
# the three readouts
# ---------------------------------------------------------------------------------------------

def lr_pointwise(Xtr, ytr, Xte, seed, scale=True):
    """Exactly 26.fit_eval("LR") when scale=True: StandardScaler, balanced classes, default C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.decision_function(Xte), clf.coef_.ravel()


def within_pairs(y, pid):
    """(wrong row, right row) for every pair of answers to the same question with both outcomes."""
    y, pid = np.asarray(y), np.asarray(pid)
    order = np.argsort(pid, kind="stable")
    W, R = [], []
    for g in np.split(order, np.flatnonzero(np.diff(pid[order])) + 1):
        w, r = g[y[g] == 1], g[y[g] == 0]
        if len(w) and len(r):
            ww, rr = np.meshgrid(w, r, indexing="ij")
            W.append(ww.ravel())
            R.append(rr.ravel())
    if not W:
        raise ValueError("no training question has both a right and a wrong answer")
    return np.concatenate(W), np.concatenate(R)


def lr_pairwise(Xtr, ytr, ptr, Xte, seed):
    """Logistic loss on within-question differences. Each pair enters twice, as (wrong - right, 1)
    and (right - wrong, 0), so no intercept is needed and the fit is symmetric. Every question with
    both outcomes is weighted equally, so a question with 25 pairs does not outvote one with 9."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    w, r = within_pairs(ytr, ptr)
    D = Ztr[w] - Ztr[r]
    q = ptr[w]
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    wt = 1.0 / cnt[inv]
    wt = wt * (len(wt) / wt.sum())
    clf = LogisticRegression(fit_intercept=False, max_iter=3000, random_state=seed)
    clf.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))],
            sample_weight=np.r_[wt, wt])
    return Zte @ clf.coef_.ravel(), clf.coef_.ravel(), int(len(np.unique(q)))


def mean_direction(Xtr, ytr, ptr, Xte):
    """No fitting beyond means: per training question with both outcomes, mean wrong minus mean
    right (standardised features); average over questions."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    d, _ = mods()["s78"].same_question_direction(Ztr, ytr, ptr)
    return Zte @ d, d


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------

def metrics(c, s, y, pid):
    wp = c["within_prompt_auroc"](s, y, pid)
    return {"pooled_auroc": float(c["pooled_auroc"](s, y)),
            "within_auroc": wp["within_prompt_auroc"], "n_pairs": wp["n_pairs"]}


def paired_difference(sa, sb, y, pid, seed):
    """Within-question AUROC of a minus b, with a question-bootstrap 95% interval (78's code)."""
    s78 = mods()["s78"]
    return s78.auroc_difference(s78.same_question_stats(sa, y, pid),
                                s78.same_question_stats(sb, y, pid), N_BOOT, seed)


# ---------------------------------------------------------------------------------------------
# QA cells
# ---------------------------------------------------------------------------------------------

def qa_seed(feats, spec, y, pid, tr, te, seed, c):
    s61 = mods()["s61"]
    out, scores = {}, {}

    core = s61.build("hosvd", feats, spec, tr, seed)
    scores["core_lr"], _ = lr_pointwise(core[tr], y[tr], core[te], seed)
    scores["core_lr_noscale"], _ = lr_pointwise(core[tr], y[tr], core[te], seed, scale=False)
    full = [(k, feats[k].shape[1], r_d) for k, _, r_d in spec]
    core_all = s61.build("hosvd", feats, full, tr, seed)
    scores["core_lr_alllayers"], _ = lr_pointwise(core_all[tr], y[tr], core_all[te], seed)
    del core, core_all

    flat = s61.build("flat_pca", feats, spec, tr, seed)
    scores["flat_lr"], w_point = lr_pointwise(flat[tr], y[tr], flat[te], seed)
    scores["flat_pairwise"], w_pair, n_q = lr_pairwise(flat[tr], y[tr], pid[tr], flat[te], seed)
    scores["flat_direction"], d = mean_direction(flat[tr], y[tr], pid[tr], flat[te])

    for a in QA_ARMS:
        out[a] = metrics(c, scores[a], y[te], pid[te])
    out["_diag"] = {
        "cos_pointwise_vs_direction": cosine(w_point, d),
        "cos_pairwise_vs_direction": cosine(w_pair, d),
        "cos_pointwise_vs_pairwise": cosine(w_point, w_pair),
        "training_questions_with_both": n_q,
        "core_width": int(sum(r_l * r_d for _, r_l, r_d in spec)),
        "core_alllayers_width": int(sum(r_l * r_d for _, r_l, r_d in full)),
        "pairwise_minus_pointwise": paired_difference(scores["flat_pairwise"], scores["flat_lr"],
                                                      y[te], pid[te], seed),
        "direction_minus_pointwise": paired_difference(scores["flat_direction"], scores["flat_lr"],
                                                       y[te], pid[te], seed),
    }
    return out


def run_qa(dataset, model_folder, data_dir, out_dir):
    s61 = mods()["s61"]
    import methods.base as B
    c = B.canonical()
    spec = s61.mods()["s44"].CONDITION_SPECS[CONDITION]
    feats, y, pid, is_known = s61.mods()["s44"].load_new_dataset(dataset, data_dir, model_folder,
                                                               condition=CONDITION)
    y, pid = np.asarray(y, dtype=int), np.asarray(pid)
    n = len(y)
    print("  [%s/%s] %d answers, %d questions, %.1f%% hallucinated"
          % (model_folder, dataset, n, len(np.unique(pid)), 100 * y.mean()), flush=True)
    per_seed = []
    t0 = time.time()
    for seed in c["seeds"]:
        tr, te = c["question_split"](is_known, pid, n, seed)
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        r = qa_seed(feats, spec, y, pid, tr, te, seed, c)
        r["seed"] = int(seed)
        per_seed.append(r)
        print("    seed %-3d " % seed + " | ".join(
            "%s %.4f/%.4f" % (a, r[a]["pooled_auroc"], r[a]["within_auroc"] or float("nan"))
            for a in QA_ARMS) + "  (%.0fs)" % (time.time() - t0), flush=True)

    summary = {a: {"pooled_mean": float(np.mean([r[a]["pooled_auroc"] for r in per_seed])),
                   "within_mean": float(np.mean([r[a]["within_auroc"] for r in per_seed]))}
               for a in QA_ARMS}
    diffs = [r["_diag"]["pairwise_minus_pointwise"] for r in per_seed]
    summary["pairwise_minus_pointwise_within"] = {
        "mean": float(np.mean([d["difference"] for d in diffs])),
        "seeds_with_interval_above_0": int(sum(d["interval"][0] > 0 for d in diffs)),
        "seeds_with_interval_below_0": int(sum(d["interval"][1] < 0 for d in diffs))}
    summary["cos_pointwise_vs_direction_mean"] = float(np.mean(
        [r["_diag"]["cos_pointwise_vs_direction"] for r in per_seed]))
    print_summary(summary, "%s/%s" % (model_folder, dataset))
    dst = os.path.join(out_dir, "wq_%s_%s.json" % (model_folder, dataset))
    s61._write_result(dst, {"dataset": dataset, "model_folder": model_folder,
                            "condition": CONDITION, "protocol": "question-level split, 5 seeds",
                            "summary": summary, "per_seed": per_seed, "complete": True,
                            "elapsed_seconds": round(time.time() - t0, 1)})


# ---------------------------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------------------------

def run_math(model_folder, dataset, out_dir, seed=0, n_folds=5):
    import torch
    import yaml
    import methods.base as B
    s78 = mods()["s78"]
    c = B.canonical()
    cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
    root = os.path.normpath(os.path.join(HERE, cfg["math"]["out_dir"], model_folder))
    d = os.path.join(root, "%s_states" % dataset)
    seq = torch.load(os.path.join(root, "%s_sequences_v1.pt" % dataset), weights_only=False)
    y_all = np.asarray(seq["all_hallucination_flag"]).astype(int)
    pid_all = np.asarray(seq["prompt_id"], dtype=np.int64)
    offsets = np.load(os.path.join(d, "offsets.npy")).astype(np.int64)
    if not np.array_equal(pid_all, np.load(os.path.join(d, "prompt_id.npy")).astype(np.int64)):
        raise SystemExit("the state store and the sequences file disagree on question ids")
    keep = np.flatnonzero(~np.load(os.path.join(d, "basis_question.npy")))
    nll = np.load(os.path.join(d, "nll.npy"))
    tokens = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
    t0 = time.time()
    A = s78.answer_means(tokens, offsets, keep)
    y, pid = y_all[keep], pid_all[keep]
    length = np.diff(offsets)[keep].astype(float)
    nll_k = np.asarray(nll, dtype=float)[keep]
    print("  [%s/%s] %d answers kept, %.1f%% wrong, features %d (%.0fs)"
          % (model_folder, dataset, len(y), 100 * y.mean(), A.shape[1], time.time() - t0),
          flush=True)

    fold, _ = s78.question_folds(pid, y, n_folds, seed)
    arms = ("mean_lr", "mean_pairwise", "mean_direction")
    S = {a: np.full(len(y), np.nan) for a in arms}
    notes = []
    for f in range(n_folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        S["mean_lr"][te], w_point = lr_pointwise(A[tr], y[tr], A[te], seed)
        S["mean_pairwise"][te], w_pair, n_q = lr_pairwise(A[tr], y[tr], pid[tr], A[te], seed)
        S["mean_direction"][te], dvec = mean_direction(A[tr], y[tr], pid[tr], A[te])
        notes.append({"fold": f, "training_questions_with_both": n_q,
                      "pooled": {a: float(c["pooled_auroc"](S[a][te], y[te])) for a in arms},
                      "cos_pointwise_vs_direction": cosine(w_point, dvec),
                      "cos_pairwise_vs_direction": cosine(w_pair, dvec)})
        print("    fold %d: " % f + " | ".join("%s pooled %.4f" % (a, notes[-1]["pooled"][a])
                                              for a in arms), flush=True)

    S["answer_length"], S["answer_nll"] = length, nll_k
    summary = {}
    for a in S:
        wp = c["within_prompt_auroc"](S[a], y, pid)
        summary[a] = {"within_auroc": wp["within_prompt_auroc"], "n_pairs": wp["n_pairs"],
                      "pooled_mean_over_folds": (float(np.mean([n["pooled"][a] for n in notes]))
                                                 if a in arms else
                                                 float(c["pooled_auroc"](S[a], y)))}
    summary["pairwise_minus_pointwise_within"] = paired_difference(
        S["mean_pairwise"], S["mean_lr"], y, pid, seed)
    summary["direction_minus_pointwise_within"] = paired_difference(
        S["mean_direction"], S["mean_lr"], y, pid, seed)
    print("\n  SUMMARY %s/%s (within-question AUROC)" % (model_folder, dataset))
    for a in S:
        print("    %-16s within %.4f   pooled %.4f" % (a, summary[a]["within_auroc"],
                                                     summary[a]["pooled_mean_over_folds"]))
    dd = summary["pairwise_minus_pointwise_within"]
    print("    pairwise minus pointwise: %+.4f  [%+.4f, %+.4f]"
          % (dd["difference"], dd["interval"][0], dd["interval"][1]))
    dst = os.path.join(out_dir, "wq_math_%s_%s.json" % (model_folder, dataset))
    mods()["s61"]._write_result(dst, {"dataset": dataset, "model_folder": model_folder,
                                      "protocol": "78's %d folds of whole questions, seed %d" % (n_folds, seed),
                                      "summary": summary, "folds": notes, "complete": True,
                                      "elapsed_seconds": round(time.time() - t0, 1)})


def print_summary(s, title):
    print("\n  SUMMARY %s (means over seeds, AUROC)" % title)
    for a in QA_ARMS:
        print("    %-18s pooled %.4f   within %.4f" % (a, s[a]["pooled_mean"], s[a]["within_mean"]))
    d = s["pairwise_minus_pointwise_within"]
    print("    pairwise minus pointwise, within: %+.4f (interval above 0 in %d/5 seeds, below 0 in %d/5)"
          % (d["mean"], d["seeds_with_interval_above_0"], d["seeds_with_interval_below_0"]))
    print("    cosine(pointwise weights, same-question direction): %.3f"
          % s["cos_pointwise_vs_direction_mean"])


# ---------------------------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------------------------

def self_test():
    """A world where the pooled loss is fooled: question difficulty lives on axis 0 (hard questions
    have mostly wrong answers and sit high on axis 0); the answer-level signal lives on axis 1, which
    also carries a large per-question offset (topic). Pooled training sees axis 1 as noisy and leans
    on axis 0; pairwise training cancels the offset. Pairwise must win within question."""
    import methods.base as B
    from sklearn.metrics import roc_auc_score
    c = B.canonical()
    rng = np.random.default_rng(0)
    Q, K, F = 300, 10, 20
    pid = np.repeat(np.arange(Q), K)
    hard = rng.uniform(0, 1, Q)
    y = (rng.uniform(0, 1, Q * K) < 0.15 + 0.7 * hard[pid]).astype(int)
    X = rng.standard_normal((Q * K, F))
    X[:, 0] += 6.0 * hard[pid] + 2.0 * rng.standard_normal(Q)[pid]
    X[:, 1] += 0.8 * y + 4.0 * rng.standard_normal(Q)[pid]   # signal axis also carries topic
    tr, te = np.flatnonzero(pid < 200), np.flatnonzero(pid >= 200)

    s_pt, w_pt = lr_pointwise(X[tr], y[tr], X[te], 0)
    s_pw, w_pw, nq = lr_pairwise(X[tr], y[tr], pid[tr], X[te], 0)
    s_dir, dvec = mean_direction(X[tr], y[tr], pid[tr], X[te])
    m_pt, m_pw = metrics(c, s_pt, y[te], pid[te]), metrics(c, s_pw, y[te], pid[te])
    print("  pointwise pooled %.3f within %.3f | pairwise pooled %.3f within %.3f | %d questions"
          % (m_pt["pooled_auroc"], m_pt["within_auroc"], m_pw["pooled_auroc"],
             m_pw["within_auroc"], nq))
    assert m_pw["within_auroc"] > m_pt["within_auroc"] + 0.02, "pairwise did not beat pointwise"
    assert abs(w_pw[0]) < abs(w_pw[1]), "pairwise weights lean on the difficulty axis"
    assert abs(dvec[1]) > abs(dvec[0]), "direction leans on the difficulty axis"
    print("  [PASS] pairwise beats pointwise within question when difficulty fools the pooled loss")

    # pairs are within one question and every wrong-right combination appears once
    w, r = within_pairs(np.array([1, 0, 0, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 2]))
    assert sorted(zip(w.tolist(), r.tolist())) == [(0, 1), (0, 2)], (w, r)
    print("  [PASS] within_pairs pairs only answers to the same question")

    # the pointwise readout is the one the paper reports (26.fit_eval LR), not a variant
    s26 = mods()["s61"].mods()["s26"]
    ref = s26.fit_eval("LR", X[tr], y[tr], X[te], 0)
    assert abs(roc_auc_score(y[te], ref) - roc_auc_score(y[te], s_pt)) < 1e-9
    print("  [PASS] lr_pointwise ranks answers exactly as 26.fit_eval('LR')")

    # a pairwise-minus-pointwise interval comes back ordered and around the point estimate
    d = paired_difference(s_pw, s_pt, y[te], pid[te], 0)
    assert d["interval"][0] <= d["difference"] <= d["interval"][1]
    print("  [PASS] bootstrap difference %+.3f [%+.3f, %+.3f]"
          % (d["difference"], d["interval"][0], d["interval"][1]))

    # the all-layers core really is wider and still fits on training rows only
    s61 = mods()["s61"]
    Xt = rng.standard_normal((120, 9, 30)).astype(np.float32)
    feats = {"core": Xt}
    a = s61.build("hosvd", feats, [("core", 5, 6)], np.arange(80), 0)
    b = s61.build("hosvd", feats, [("core", 9, 6)], np.arange(80), 0)
    assert a.shape[1] == 30 and b.shape[1] == 54
    print("  [PASS] all-layers core has width 9 x r_F (54) against 5 x r_F (30)")
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--model_folder")
    p.add_argument("--math", action="store_true", help="GSM8K token-mean arms instead of a QA cell")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if not a.model_folder:
        raise SystemExit("--model_folder is required (or --self-test)")
    os.makedirs(a.out_dir, exist_ok=True)
    if a.math:
        run_math(a.model_folder, a.dataset or "gsm8k", a.out_dir)
        return
    if not a.dataset:
        raise SystemExit("--dataset is required for a QA cell")
    data_dir = a.data_dir
    if not data_dir:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    run_qa(a.dataset, a.model_folder, data_dir, a.out_dir)


if __name__ == "__main__":
    main()
