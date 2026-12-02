"""
96_within_question_full.py -- the within-question experiment that round 2 agreed on, in full. CPU.

WHY. All three agents proposed training the detector on comparisons between answers to the same question.
Wave 1 ran a small, untuned part of that plan (91). This is the rest of it, with every reader tuned the same way
(93): pairwise loss, shrunk within-question Fisher, question-centred PCA, a two-part score that keeps the question
signal, the joint question + text + length + likelihood baseline, and results on pairs matched for length and
likelihood. Both feature sets, flat PCA and the Tucker-2 core. GSM8K on token means, as agreed.

READERS (tuned on 3 inner folds of whole training questions; each is run twice, once at the setting chosen for the
within-question score "__w", once at the setting chosen for the pooled score "__p")
  <set>_point        ordinary logistic regression                         <set> = flat | core | qcpca (question-centred PCA)
  <set>_pair         pairwise loss on same-question differences           (flat, core)
  flat_fisher        shrunk within-question Fisher direction
  flat_fisher_class  within-class covariance Fisher (the closest published baseline, DTS, in spirit)
  flat_direction     the no-fitting limit of the Fisher reader
  flat_twohead       z(pair) + gamma z(point): one score that keeps a question-level part. THE PRIMARY CANDIDATE.
  lotus_forest, flat_forest   as reported (no tuning)
TEXT, sees no hidden state
  answer_length (words, direction learned), answer_nll (higher = more suspicious; needs 94's file)
  text_tfidf, text_encoder    answer text only
  joint_encoder, joint_tfidf  question or passage text + answer text + length + likelihood (GPT's baseline)
MATCHED PAIRS
  right and wrong answers to the same question whose lengths differ by at most 1 token and whose mean likelihood
  differs by at most 0.1 SD (tight), or 2 tokens and 0.2 SD (loose). GSM8K: 10 and 20 tokens. If a detector ranks
  these pairs at 0.5, its signal is length and likelihood.

RULES (fixed before the run)
  KEEP within-question training, for the primary candidate (flat_twohead; on GSM8K mean_twohead), against the tuned
    point reader of the same features:
      GSM8K    within-question gain >= 2.0 with the interval above 0
      QA       within-question gain >= 1.0 in at least 2 of 4 cells
      pooled   loses at most 2.0 against the point reader chosen for the pooled score, in all 5 settings
  DROP if the within-question difference is within 0.5 in all 5 settings. Otherwise UNDECIDED, reported as it is.
  TEXT the hidden states carry more than the text readers (best of all six) if LOTUS is ahead within question by
    >= 2.0 with the interval above 0 in >= 4 of 5 settings; "text explains it" if the best text reader is within
    2.0 or ahead in >= 3 of 5; otherwise in between.
  PAIRS a point reader scoring >= 60 on tight matched pairs in >= 3 of 4 QA cells has a non-surface signal; <= 55 in
    all 4 means the within-question signal is length and likelihood (DeepSeek's rule).

  python 96_within_question_full.py --self-test
  python 96_within_question_full.py --dataset tydiqa_gp --model_folder qwen-2.5-7b-instruct
  python 96_within_question_full.py --math --model_folder qwen-2.5-7b-instruct
  python 96_within_question_full.py --summarize
"""

import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DEFAULT_OUT = os.path.join(HERE, "results", "within_question_full")
CONDITION = "triple_concat"
N_BOOT = 2000
QA_CALIPERS = {"tight": (1.0, 0.1), "loose": (2.0, 0.2)}
MATH_CALIPERS = {"tight": (10.0, 0.1), "loose": (20.0, 0.2)}
TEXT_ARMS = ("text_tfidf", "text_encoder", "joint_encoder", "joint_tfidf", "answer_length", "answer_nll")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def mods():
    if not _mods:
        s92 = _load("s92", "92_text_and_forest.py")
        m = s92.mods()
        _mods.update({"s92": s92, "s93": _load("s93", "93_tuned_readers.py"),
                      "s94": _load("s94", "94_answer_nll.py"), "s61": m["s61"], "s26": m["s26"],
                      "s44": m["s44"], "s78": m["s78"], "s43": m["s61"].mods()["s43"]})
    return _mods


# ---------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------

def question_residuals(M, pid):
    """Each row minus the mean of its question's rows. A sparse group average, because M can be 9,000 x 64,000."""
    from scipy import sparse
    q, inv = np.unique(pid, return_inverse=True)
    inv = inv.ravel()
    n_q = np.bincount(inv)
    G = sparse.csr_matrix((1.0 / n_q[inv], (inv, np.arange(len(inv)))), shape=(len(q), len(inv)), dtype=np.float32)
    return M - (G @ np.asarray(M, dtype=np.float32))[inv]


def question_centred_pca(feats, spec, tr, pid, seed):
    """Per block: scale as 61, take the training answers' residuals around their question's mean, fit a PCA basis on
    those residuals, project every answer (minus the training mean). Width = the core's width."""
    s61, s43 = mods()["s61"], mods()["s43"]
    parts = []
    for i, (key, r_l, r_d) in enumerate(spec):
        Xs = s43.robust_scale_3d(feats[key], tr)
        M = Xs.reshape(len(Xs), -1)
        _, comp = s61._fit_pca(question_residuals(M[tr], pid[tr]), r_l * r_d, seed + i)
        parts.append((M - M[tr].mean(axis=0, keepdims=True)) @ comp)
    return np.concatenate(parts, axis=1)


def feature_sets(feats, spec, tr, pid, seed):
    s61 = mods()["s61"]
    return {"flat": s61.build("flat_pca", feats, spec, tr, seed),
            "core": s61.build("hosvd", feats, spec, tr, seed),
            "qcpca": question_centred_pca(feats, spec, tr, pid, seed)}


def token_mean_tensor(model_folder, dataset, pid):
    """(N, 9, D) mean hidden state of each answer's tokens, from 69's store, or None when it is not there.
    The store was written for a Tucker-3 study and may have been deleted to free space."""
    d = os.path.abspath(os.path.join(HERE, "..", "data-tokenstates", model_folder, dataset))
    if not os.path.exists(os.path.join(d, "meta.json")):
        return None, "token store missing (%s)" % d
    if not np.array_equal(np.load(os.path.join(d, "prompt_id.npy")).astype(np.int64), np.asarray(pid, dtype=np.int64)):
        return None, "token store has different question ids"
    off = np.load(os.path.join(d, "offsets.npy")).astype(np.int64)
    T = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
    out = np.empty((len(off) - 1,) + T.shape[1:], dtype=np.float32)
    for n in range(len(out)):
        a, b = off[n], off[n + 1]
        out[n] = np.asarray(T[a:b], dtype=np.float32).mean(0) if b > a else 0.0
    return out, "token store used"


# ---------------------------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------------------------

def scalar_features(texts, n_tok, nll):
    w = np.asarray([len(t.split()) for t in texts], dtype=np.float64)
    n = np.asarray(n_tok, dtype=np.float64)
    cols = [np.log1p(w), np.log1p(n), (w == 0).astype(float)]
    if nll is not None:
        v = np.asarray(nll, dtype=np.float64)
        bad = ~np.isfinite(v)
        fill = np.nanmean(v) if (~bad).any() else 0.0
        cols += [np.where(bad, fill, v), bad.astype(float)]
    return np.stack(cols, axis=1)


def decode_prompts(seq, rows, pid, tok):
    """{question id: prompt text}, decoded once per question from the pinned token ids. The ten answers of a
    question share their prompt."""
    out = {}
    for j, i in enumerate(rows):
        q = int(pid[j])
        if q not in out:
            ids = seq["input_ids"][i]
            pl = int(seq["prompt_len"][i])
            ids = ids[:pl] if hasattr(ids, "__len__") else ids
            out[q] = tok.decode([int(t) for t in ids], skip_special_tokens=True)
    return out


class TextInputs:
    """Everything the text readers need for the rows of one cell; frozen encoder vectors once per cell."""

    def __init__(self, texts, n_tok, prompts, pid, nll, encoder):
        s92 = mods()["s92"]
        tok, model = encoder
        self.texts = texts
        self.n_tok = np.asarray(n_tok)
        self.nll = None if nll is None else np.asarray(nll, dtype=np.float64)
        self.pid = np.asarray(pid)
        self.E = s92.encode(texts, tok, model)
        qs = sorted(set(self.pid.tolist()))
        Eq = s92.encode([prompts[q] for q in qs], tok, model)
        self.Q = {q: Eq[k] for k, q in enumerate(qs)}
        self.prompts = prompts
        self.words = s92.word_count(texts)
        self.scalars = scalar_features(texts, self.n_tok, self.nll)
        self._joint = None

    def joint_dense(self):
        if self._joint is None:
            q = np.stack([self.Q[int(p)] for p in self.pid])
            a = self.E
            self._joint = np.concatenate([q, a, q * a, np.abs(q - a), self.scalars], axis=1)
        return self._joint

    def joint_sparse(self, rows_tr):
        """TF-IDF of the answer and of the question or passage, vocabularies fitted on the training rows only, plus
        the standardised scalars. Returns (X, notes)."""
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import StandardScaler
        va = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vq = TfidfVectorizer(ngram_range=(1, 1), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
                             max_features=20000)
        ans = [self.texts[i] for i in rows_tr]
        va.fit(ans)
        prom = [self.prompts[int(p)] for p in self.pid[rows_tr]]
        vq.fit(prom)
        Xa = va.transform(self.texts)
        Xq = vq.transform([self.prompts[int(p)] for p in self.pid])
        sc = StandardScaler().fit(self.scalars[rows_tr])
        X = sparse.hstack([Xa, Xq, sparse.csr_matrix(sc.transform(self.scalars))]).tocsr()
        return X, {"answer_vocabulary": int(len(va.vocabulary_)), "question_vocabulary": int(len(vq.vocabulary_))}


# ---------------------------------------------------------------------------------------------
# readers on one feature set
# ---------------------------------------------------------------------------------------------

def add_tuned(S, info, name, t):
    for crit in ("within", "pooled"):
        S["%s__%s" % (name, crit[0])] = t[crit]["scores"]
    info[name] = {k: {"value": t[k]["value"], "edge": t[k]["edge"]} for k in ("within", "pooled")}


def hidden_readers(X, y, pid, tr, te, seed, c, prefix, pair=False, fisher=False, direction=False, twohead=False):
    """Tunes the readers on one feature matrix X (rows of the whole cell). Returns (scores, info)."""
    s93 = mods()["s93"]
    S, info, done = {}, {}, {}
    ytr, ptr = y[tr], pid[tr]

    def fit(name, path, grid):
        t = s93.tuned(path, grid, X[tr], ytr, ptr, X[te], c, seed=seed)
        add_tuned(S, info, name, t)
        done[name] = t
        return t
    point = fit(prefix + "_point", s93.point_path, s93.C_GRID)
    if pair:
        fit(prefix + "_pair", s93.pair_path, s93.C_GRID)
    if fisher:
        fit(prefix + "_fisher", s93.fisher_question, s93.LAMBDA_GRID)
        fit(prefix + "_fisher_class", s93.fisher_class, s93.LAMBDA_GRID)
    if direction:
        Za, Zb = s93.standardise(X[tr], X[te])
        _, d, _ = s93.question_stats(Za, ytr, ptr)
        S[prefix + "_direction"] = Zb @ d
    if twohead:
        th = s93.two_head(done[prefix + "_pair"], point, ytr, ptr, c)
        S[prefix + "_twohead"] = th["scores"]
        info[prefix + "_twohead"] = {"gamma": th["value"], "edge": th["edge"]}
    return S, info


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def direction_diagnostics(X, y, pid, tr, seed, c, C):
    """Google's check, on one feature set: is the ordinary reader's weight vector near the same-question direction
    (cos_point_within), and near the direction that separates hard from easy questions (cos_point_between)? The
    within- and between-question directions themselves (cos_within_between)."""
    s93 = mods()["s93"]
    from sklearn.linear_model import LogisticRegression
    Za, _ = s93.standardise(X[tr], X[tr[:2]])
    ytr, ptr = y[tr], pid[tr]
    _, d_w, _ = s93.question_stats(Za, ytr, ptr)
    q, inv = np.unique(ptr, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((len(q), Za.shape[1]))
    np.add.at(sums, inv, Za)
    n = np.bincount(inv)
    rate = np.bincount(inv, weights=ytr) / n
    m = sums / n[:, None]
    d_b = ((rate - rate.mean())[:, None] * (m - m.mean(0))).mean(0)
    w = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed, C=C).fit(Za, ytr).coef_.ravel()
    return {"cos_point_within": cosine(w, d_w), "cos_point_between": cosine(w, d_b),
            "cos_within_between": cosine(d_w, d_b), "point_C": float(C)}


def text_readers(T, y, pid, tr, te, seed, c):
    s92, s93 = mods()["s92"], mods()["s93"]
    S, info = {}, {}
    ytr, ptr = y[tr], pid[tr]
    vec, Xtr_t = s92.fit_tfidf([T.texts[i] for i in tr])
    Xte_t = vec.transform([T.texts[i] for i in te])
    from scipy import sparse
    stack = sparse.vstack([Xtr_t, Xte_t]).tocsr()
    ntr = len(tr)
    for name, t in (("text_tfidf", s93.tuned(s93.point_path, s93.C_GRID, stack[:ntr], ytr, ptr, stack[ntr:], c,
                                              seed=seed, scale=False)),
                    ("text_encoder", s93.tuned(s93.point_path, s93.C_GRID, T.E[tr], ytr, ptr, T.E[te], c,
                                               seed=seed)),
                    ("joint_encoder", s93.tuned(s93.point_path, s93.C_GRID, T.joint_dense()[tr], ytr, ptr,
                                                T.joint_dense()[te], c, seed=seed))):
        add_tuned(S, info, name, t)
    Xj, notes = T.joint_sparse(tr)
    t = s93.tuned(s93.point_path, s93.C_GRID, Xj[tr], ytr, ptr, Xj[te], c, seed=seed, scale=False)
    add_tuned(S, info, "joint_tfidf", t)
    info["joint_tfidf"].update(notes)
    L = np.log1p(T.words)
    S["answer_length"] = s92.mods()["s26"].fit_eval("LR", L[tr], ytr, L[te], seed)
    if T.nll is not None:
        v = T.nll[te]
        S["answer_nll"] = np.where(np.isfinite(v), v, np.nanmean(T.nll[tr]))
    return S, info


# ---------------------------------------------------------------------------------------------
# matched pairs
# ---------------------------------------------------------------------------------------------

def matched_block(S, names, y, pid, te, length, nll, calipers, draws):
    """{caliper: {"n_pairs", "arms": {name: {"auroc", "interval"}}}} on the test rows. length, nll: whole-cell arrays."""
    s93 = mods()["s93"]
    out = {}
    for label, (cl, cn) in calipers.items():
        pairs = s93.matched_pairs(y[te], pid[te], length[te], None if nll is None else nll[te], cl, cn)
        res = {"n_pairs": int(len(pairs[0])), "calipers": {"tokens": cl, "nll_sd": None if nll is None else cn},
               "arms": {}, "draws": {}}
        if len(pairs[0]) >= 20:
            for a in names:
                point, d = s93.matched_auroc(S[a], y[te], pid[te], pairs, draws)
                res["arms"][a] = point
                res["draws"][a] = d
        out[label] = res
    return out


def average_matched(blocks, names):
    """Average the per-unit matched AUROCs and their question-bootstrap draws over seeds or folds."""
    out = {}
    for label in blocks[0]:
        n = [b[label]["n_pairs"] for b in blocks]
        arms = {}
        ok = [b for b in blocks if b[label]["arms"]]
        for a in names:
            vals = [b[label]["arms"].get(a) for b in ok]
            if not vals or any(v is None for v in vals):
                continue
            d = np.mean([b[label]["draws"][a] for b in ok], axis=0)
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            arms[a] = {"auroc": float(np.mean(vals)), "interval": [float(lo), float(hi)]}
        out[label] = {"n_pairs_mean": float(np.mean(n)), "n_pairs": n, "units_with_enough_pairs": len(ok),
                      "calipers": blocks[0][label]["calipers"], "arms": arms}
    return out


# ---------------------------------------------------------------------------------------------
# QA cells
# ---------------------------------------------------------------------------------------------

def run_qa(dataset, model_folder, data_dir, out_dir):
    import torch
    import yaml
    from transformers import AutoTokenizer
    m = mods()
    s92, s93, s94 = m["s92"], m["s93"], m["s94"]
    c = s93.canonical()
    t0 = time.time()
    with open(os.path.join(HERE, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    model_id = next(x["id"] for x in cfg["models"] if x["folder"] == model_folder)
    encoder = s92.load_encoder()
    tok = AutoTokenizer.from_pretrained(model_id)          # decodes the prompts; fails in seconds if absent
    feats, y, pid, is_known = m["s44"].load_new_dataset(dataset, data_dir, model_folder, condition=CONDITION)
    y, pid = np.asarray(y, dtype=int), np.asarray(pid)
    texts, _ = s92.load_texts(data_dir, model_folder, dataset, y, pid)
    seq = torch.load(os.path.join(data_dir, model_folder, "%s_sequences_v1.pt" % dataset), weights_only=False)
    n_tok = np.asarray([len(seq["input_ids"][i]) - int(seq["prompt_len"][i]) for i in range(len(y))])
    prompts = decode_prompts(seq, range(len(y)), pid, tok)
    nll_file = s94.load_answer_nll(data_dir, model_folder, dataset, pid)
    nll = None if nll_file is None else nll_file[0]
    del seq
    print("  [%s/%s] %d answers, %d questions, %.1f%% hallucinated | likelihoods: %s (%.0fs)"
          % (model_folder, dataset, len(y), len(np.unique(pid)), 100 * y.mean(),
             "found" if nll is not None else "MISSING (run 94 first); length-only matching, no likelihood arm",
             time.time() - t0), flush=True)
    T = TextInputs(texts, n_tok, prompts, pid, nll, encoder)
    print("    text inputs encoded (%.0fs)" % (time.time() - t0), flush=True)
    means, mean_note = token_mean_tensor(model_folder, dataset, pid)
    print("    token means: %s" % mean_note, flush=True)
    spec = m["s44"].CONDITION_SPECS[CONDITION]
    draws = s92.QuestionDraws(pid, N_BOOT, seed=0)
    points, boots, per_seed, blocks, diags = [], [], [], [], []
    for seed in c["seeds"]:
        tr, te = c["question_split"](is_known, pid, len(y), seed)
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        X = feature_sets(feats, spec, tr, pid, seed)
        S, info = {}, {}
        for prefix, kw in (("flat", dict(pair=True, fisher=True, direction=True, twohead=True)),
                           ("core", dict(pair=True)), ("qcpca", dict())):
            s, i = hidden_readers(X[prefix], y, pid, tr, te, seed, c, prefix, **kw)
            S.update(s)
            info.update(i)
        S["lotus_forest"] = m["s26"].fit_eval("RF", X["core"][tr], y[tr], X["core"][te], seed)
        S["flat_forest"] = m["s26"].fit_eval("RF", X["flat"][tr], y[tr], X["flat"][te], seed)
        if means is not None:
            Zm = m["s61"].reduce_flat_pca(means, tr, 14, 64, seed)
            s, i = hidden_readers(Zm, y, pid, tr, te, seed, c, "tokenmean", pair=True, twohead=True)
            S.update(s)
            info.update(i)
        s, i = text_readers(T, y, pid, tr, te, seed, c)
        S.update(s)
        info.update(i)
        diags.append(dict(direction_diagnostics(X["flat"], y, pid, tr, seed, c,
                                                info["flat_point"]["pooled"]["value"]), seed=int(seed)))
        pt, bt = s92.score_unit(c, draws, S, tuple(S), y[te], pid[te])
        points.append(pt)
        boots.append(bt)
        per_seed.append({"seed": int(seed), "chosen": info})
        blocks.append(matched_block(S, [a for a in S], y, pid, te, n_tok.astype(float), nll, QA_CALIPERS, draws))
        print("    seed %-3d within: flat point %.4f pair %.4f fisher %.4f twohead %.4f | core point %.4f pair %.4f "
              "| qcpca %.4f | LOTUS %.4f | best text %.4f  (%.0fs)"
              % (seed, pt["flat_point__w"]["within_auroc"], pt["flat_pair__w"]["within_auroc"],
                 pt["flat_fisher__w"]["within_auroc"], pt["flat_twohead"]["within_auroc"],
                 pt["core_point__w"]["within_auroc"], pt["core_pair__w"]["within_auroc"],
                 pt["qcpca_point__w"]["within_auroc"], pt["lotus_forest"]["within_auroc"],
                 max(pt[a + sfx]["within_auroc"] for a in TEXT_ARMS[:4] for sfx in ("__w",)), time.time() - t0),
              flush=True)

    arms = tuple(points[0])
    summary = s92.summarize(points, boots, arms, qa_pairs(arms))
    payload = {"dataset": dataset, "model_folder": model_folder, "condition": CONDITION, "kind": "qa",
               "protocol": "question-level split (paper protocol), 5 seeds; readers tuned on 3 inner folds",
               "likelihoods": nll is not None, "token_means": mean_note, "n_boot": N_BOOT,
               "summary": summary, "per_seed": per_seed, "matched_pairs": average_matched(blocks, arms),
               "direction_diagnostics": diags, "complete": True, "elapsed_seconds": round(time.time() - t0, 1)}
    m["s61"]._write_result(os.path.join(out_dir, "wqf_%s_%s.json" % (model_folder, dataset)), payload)
    edge_report(per_seed)


def qa_pairs(arms):
    """Differences with intervals. 'flat_twohead' against the point reader chosen for the within-question score
    (within) and for the pooled score (pooled); the same for each secondary reader; text against LOTUS and flat point."""
    pairs = []
    for main in ("flat", "mean", "tokenmean"):
        for cand in ("twohead", "pair__w", "fisher__w", "fisher_class__w"):
            for reference in ("point__w", "point__p"):
                a, b = "%s_%s" % (main, cand), "%s_%s" % (main, reference)
                if a in arms and b in arms:
                    pairs.append((a, b))
    for p in ("core", "qcpca"):
        for cand in ("point__w", "pair__w"):
            a, b = "%s_%s" % (p, cand), "flat_point__w"
            if a in arms and b in arms:
                pairs.append((a, b))
    for t in TEXT_ARMS:
        for suffix in ("", "__w", "__p"):
            b = t + suffix
            if b not in arms:
                continue
            pairs.append(("lotus_forest", b))
            pairs.append(("flat_point__w", b))
            if "mean_point__w" in arms:
                pairs.append(("mean_point__w", b))
            break
    if "lotus_forest" in arms and "flat_point__w" in arms:
        pairs.append(("lotus_forest", "flat_point__w"))
    if "lotus_forest" in arms and "mean_point__w" in arms:
        pairs.append(("lotus_forest", "mean_point__w"))
    seen, out = set(), []
    for p in pairs:
        if p not in seen and p[0] in arms and p[1] in arms:
            seen.add(p)
            out.append(p)
    return out


def edge_report(per_unit):
    hi, lo = set(), set()
    for u in per_unit:
        for name, v in u["chosen"].items():
            for k in ("within", "pooled"):
                e = v.get(k, {}).get("edge") if isinstance(v.get(k), dict) else None
                if e == "weak_end":
                    hi.add(name)
                elif e == "limit_end":
                    lo.add(name)
    print("  readers that chose the least regularised value on the grid in some unit (the best may lie beyond it): %s"
          % (sorted(hi) or "none"))
    print("  readers that chose the no-fitting limit in some unit: %s" % (sorted(lo) or "none"), flush=True)


# ---------------------------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------------------------

def run_math(model_folder, dataset, out_dir, seed=0, n_folds=5):
    import torch
    import yaml
    from transformers import AutoTokenizer
    m = mods()
    s78, s92, s93 = m["s78"], m["s92"], m["s93"]
    c = s93.canonical()
    t0 = time.time()
    with open(os.path.join(HERE, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    model_id = next(x["id"] for x in cfg["models"] if x["folder"] == model_folder)
    encoder = s92.load_encoder()
    tok = AutoTokenizer.from_pretrained(model_id)
    root = os.path.normpath(os.path.join(HERE, cfg["math"]["out_dir"], model_folder))
    d = os.path.join(root, "%s_states" % dataset)
    seq = torch.load(os.path.join(root, "%s_sequences_v1.pt" % dataset), weights_only=False)
    y_all = np.asarray(seq["all_hallucination_flag"]).astype(int)
    pid_all = np.asarray(seq["prompt_id"], dtype=np.int64)
    offsets = np.load(os.path.join(d, "offsets.npy")).astype(np.int64)
    if not np.array_equal(pid_all, np.load(os.path.join(d, "prompt_id.npy")).astype(np.int64)):
        raise SystemExit("the state store and the sequences file disagree on question ids")
    keep = np.flatnonzero(~np.load(os.path.join(d, "basis_question.npy")))
    y, pid = y_all[keep], pid_all[keep]
    texts = [str(seq["decoded_text"][i]) for i in keep]
    nll = np.asarray(np.load(os.path.join(d, "nll.npy")), dtype=np.float64)[keep]
    n_tok = np.diff(offsets)[keep].astype(float)
    prompts = decode_prompts(seq, keep, pid, tok)
    A = s78.answer_means(np.load(os.path.join(d, "tokens.npy"), mmap_mode="r"), offsets, keep)
    feats = s78.load_lotus(d, keep)
    spec = m["s44"].CONDITION_SPECS[CONDITION]
    print("  [%s/%s] %d answers, %d questions, %.1f%% wrong, token means %s (%.0fs)"
          % (model_folder, dataset, len(y), len(np.unique(pid)), 100 * y.mean(), A.shape, time.time() - t0),
          flush=True)
    T = TextInputs(texts, n_tok, prompts, pid, nll, encoder)
    print("    text inputs encoded (%.0fs)" % (time.time() - t0), flush=True)
    fold, _ = s78.question_folds(pid, y, n_folds, seed)
    draws = s92.QuestionDraws(pid, N_BOOT, seed=0)
    points, boots, per_fold, blocks, diags = [], [], [], [], []
    for f in range(n_folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        S, info = {}, {}
        s, i = hidden_readers(A, y, pid, tr, te, seed, c, "mean", pair=True, fisher=True, direction=True, twohead=True)
        S.update(s)
        info.update(i)
        X = feature_sets(feats, spec, tr, pid, seed)
        for prefix, kw in (("flat", dict(pair=True, twohead=True)), ("qcpca", dict())):
            s, i = hidden_readers(X[prefix], y, pid, tr, te, seed, c, prefix, **kw)
            S.update(s)
            info.update(i)
        S["lotus_forest"] = m["s26"].fit_eval("RF", X["core"][tr], y[tr], X["core"][te], seed)
        S["flat_forest"] = m["s26"].fit_eval("RF", X["flat"][tr], y[tr], X["flat"][te], seed)
        s, i = text_readers(T, y, pid, tr, te, seed, c)
        S.update(s)
        info.update(i)
        diags.append(dict(direction_diagnostics(A, y, pid, tr, seed, c, info["mean_point"]["pooled"]["value"]),
                          fold=int(f)))
        pt, bt = s92.score_unit(c, draws, S, tuple(S), y[te], pid[te])
        points.append(pt)
        boots.append(bt)
        per_fold.append({"fold": int(f), "chosen": info})
        blocks.append(matched_block(S, list(S), y, pid, te, n_tok, nll, MATH_CALIPERS, draws))
        print("    fold %d within: mean point %.4f pair %.4f fisher %.4f twohead %.4f | flat point %.4f pair %.4f | "
              "LOTUS %.4f  (%.0fs)"
              % (f, pt["mean_point__w"]["within_auroc"], pt["mean_pair__w"]["within_auroc"],
                 pt["mean_fisher__w"]["within_auroc"], pt["mean_twohead"]["within_auroc"],
                 pt["flat_point__w"]["within_auroc"], pt["flat_pair__w"]["within_auroc"],
                 pt["lotus_forest"]["within_auroc"], time.time() - t0), flush=True)
    arms = tuple(points[0])
    summary = s92.summarize(points, boots, arms, qa_pairs(arms))
    payload = {"dataset": dataset, "model_folder": model_folder, "condition": CONDITION, "kind": "math",
               "protocol": "78's %d folds of whole questions, seed %d; readers tuned on 3 inner folds" % (n_folds, seed),
               "likelihoods": True, "n_boot": N_BOOT, "summary": summary, "per_seed": per_fold,
               "matched_pairs": average_matched(blocks, arms), "direction_diagnostics": diags, "complete": True,
               "elapsed_seconds": round(time.time() - t0, 1)}
    m["s61"]._write_result(os.path.join(out_dir, "wqf_math_%s_%s.json" % (model_folder, dataset)), payload)
    edge_report(per_fold)


# ---------------------------------------------------------------------------------------------
# rules and tables over finished cells
# ---------------------------------------------------------------------------------------------

def load_cells(out_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(out_dir, "wqf_*.json"))):
        d = json.load(open(p))
        if d.get("complete"):
            out.append(d)
    return out


def pair_entry(d, a, b, key):
    return d["summary"]["pairs"]["%s_minus_%s" % (a, b)][key]


def candidate_names(d):
    """(candidate, reference for the within-question score, reference for the pooled score)"""
    if d["kind"] == "math":
        return "mean_twohead", "mean_point__w", "mean_point__p"
    return "flat_twohead", "flat_point__w", "flat_point__p"


def apply_rules(cells):
    """The three rules of the docstring. Returns a dict of findings (plain text) and the numbers behind them."""
    out = {}
    qa = [d for d in cells if d["kind"] == "qa"]
    math_ = [d for d in cells if d["kind"] == "math"]
    gains, g_rows = [], []
    for d in cells:
        cand, rw, rp = candidate_names(d)
        w = pair_entry(d, cand, rw, "within")
        p = pair_entry(d, cand, rp, "pooled")
        g_rows.append({"setting": "%s/%s" % (d["model_folder"], d["dataset"]), "kind": d["kind"],
                       "within_gain": 100 * w["difference"], "within_interval": [100 * v for v in w["interval"]],
                       "pooled_loss": -100 * p["difference"]})
    math_rows = [r for r in g_rows if r["kind"] == "math"]
    qa_rows = [r for r in g_rows if r["kind"] == "qa"]
    keep = None
    if len(cells) == 5 and len(math_rows) == 1 and len(qa_rows) == 4:
        c_math = math_rows[0]["within_gain"] >= 2.0 and math_rows[0]["within_interval"][0] > 0
        c_qa = sum(r["within_gain"] >= 1.0 for r in qa_rows) >= 2
        c_pool = all(r["pooled_loss"] <= 2.0 for r in g_rows)
        within_half = all(abs(r["within_gain"]) <= 0.5 for r in g_rows)
        keep = "KEEP" if (c_math and c_qa and c_pool) else ("DROP" if within_half else "UNDECIDED")
        out["keep_rule"] = {"verdict": keep, "gsm8k_gain_ok": bool(c_math), "qa_gain_ok": bool(c_qa),
                            "pooled_loss_ok": bool(c_pool), "within_0.5_everywhere": bool(within_half)}
    else:
        out["keep_rule"] = {"verdict": "INCOMPLETE (%d of 5 settings finished)" % len(cells)}
    out["keep_rule"]["settings"] = g_rows

    ahead = near = 0
    t_rows = []
    for d in cells:
        A = {a: v["within_mean"] for a, v in d["summary"]["arms"].items()}
        texts = []
        for t in TEXT_ARMS:
            for name in (t + "__w", t):
                if name in A:
                    texts.append(name)
                    break
        best = max(texts, key=lambda a: A[a])
        e = pair_entry(d, "lotus_forest", best, "within") \
            if "lotus_forest_minus_%s" % best in d["summary"]["pairs"] else None
        gap = A["lotus_forest"] - A[best]
        lo = None if e is None else e["interval"][0]
        ok = gap >= 0.020 and (lo is not None and lo > 0)
        close = gap <= 0.020
        ahead += int(ok)
        near += int(close)
        t_rows.append({"setting": "%s/%s" % (d["model_folder"], d["dataset"]), "LOTUS": 100 * A["lotus_forest"],
                       "best_text_reader": best, "best_text": 100 * A[best], "gap": 100 * gap,
                       "interval_low": None if lo is None else 100 * lo})
    verdict = "HIDDEN STATES CARRY MORE" if ahead >= 4 else ("TEXT EXPLAINS IT" if near >= 3 else "IN BETWEEN")
    out["text_rule"] = {"verdict": verdict if len(cells) == 5 else "INCOMPLETE (%d of 5 settings finished)" % len(cells),
                        "settings": t_rows}

    m_rows = []
    for d in qa:
        mp = d["matched_pairs"].get("tight", {})
        e = mp.get("arms", {})
        arm = "flat_point__w" if "flat_point__w" in e else None
        m_rows.append({"setting": "%s/%s" % (d["model_folder"], d["dataset"]), "n_pairs": mp.get("n_pairs_mean"),
                       "point_reader": None if arm is None else 100 * e[arm]["auroc"],
                       "lotus_forest": None if "lotus_forest" not in e else 100 * e["lotus_forest"]["auroc"],
                       "likelihood_used": mp.get("calipers", {}).get("nll_sd") is not None})
    vals = [r["point_reader"] for r in m_rows if r["point_reader"] is not None]
    if len(vals) == 4:
        out["matched_rule"] = {"verdict": ("NON-SURFACE SIGNAL" if sum(v >= 60 for v in vals) >= 3 else
                                           "SURFACE-DRIVEN (length and likelihood)" if all(v <= 55 for v in vals) else
                                           "IN BETWEEN"), "settings": m_rows}
    else:
        out["matched_rule"] = {"verdict": "INCOMPLETE", "settings": m_rows}
    return out


def summarize_all(out_dir):
    cells = load_cells(out_dir)
    if not cells:
        raise SystemExit("no complete cells in %s" % out_dir)
    for d in cells:
        A = d["summary"]["arms"]
        print("\n  %s / %s  (AUROC x 100; within-question, pooled)" % (d["model_folder"], d["dataset"]))
        order = [a for a in sorted(A) if a.endswith("__w") or not a.endswith("__p")]
        for a in order:
            print("    %-24s within %.1f   pooled %.1f" % (a, 100 * A[a]["within_mean"], 100 * A[a]["pooled_mean"]))
        mp = d["matched_pairs"]
        for label in ("tight", "loose"):
            e = mp[label]
            print("    matched pairs, %-5s (%s tokens, %s SD): %.0f pairs per unit | " %
                  (label, e["calipers"]["tokens"], e["calipers"]["nll_sd"], e["n_pairs_mean"]) + "  ".join(
                      "%s %.1f" % (a.replace("__w", ""), 100 * v["auroc"]) for a, v in sorted(e["arms"].items())
                      if a.endswith("__w") or not a.endswith("__p")))
        dd = d["direction_diagnostics"]
        print("    cosines (means over units): point vs within-question %.2f, point vs between-question %.2f, "
              "within vs between %.2f" % tuple(float(np.mean([x[k] for x in dd]))
                                               for k in ("cos_point_within", "cos_point_between", "cos_within_between")))
    print("\n  THE RULES (fixed before the run)")
    r = apply_rules(cells)
    for k in ("keep_rule", "text_rule", "matched_rule"):
        print("    %-13s %s" % (k, r[k]["verdict"]))
        for row in r[k]["settings"]:
            print("        " + "  ".join("%s %s" % (kk, ("%.2f" % vv if isinstance(vv, float) else vv))
                                          for kk, vv in row.items()))
    print()
    return r


# ---------------------------------------------------------------------------------------------
# self-test: the new parts alone, then both run paths end to end on fake data
# ---------------------------------------------------------------------------------------------

class FakeTok:
    def __init__(self, ids_to_word):
        self.m = ids_to_word

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.m[int(i)] for i in ids)


class FakeEncoderTok:
    """Word hashing 'encoder' so self-tests need no download: a bag of words into 32 hashed cells, then unit length."""

    def __init__(self):
        self.truncation_side = "left"


def fake_encode(texts, tok, model, max_tokens=256, batch=64, probe=("first", "middle", "last")):
    out = np.zeros((len(texts), 32), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in str(t).split():
            out[i, sum(ord(ch) for ch in w) % 32] += 1.0
        n = np.linalg.norm(out[i])
        out[i] /= n if n > 0 else 1.0
    return out


def fake_npz(tmp, mf, ds, n_q=60, K=10, F=20, seed=0):
    """QA-format fake dataset, with a difficulty signal on the question part and an answer signal within questions.
    Every answer starts with a word naming its question, so text readers could read difficulty."""
    rng = np.random.default_rng(seed)
    N = n_q * K
    pid = np.repeat(np.arange(n_q), K)
    hard = rng.uniform(0, 1, n_q)
    y = (rng.uniform(size=N) < 0.1 + 0.75 * hard[pid]).astype(int)
    q_part = 2.0 * hard[pid][:, None, None] * np.ones((1, 9, 1))
    base = rng.standard_normal((N, 9, F))
    base[:, :, 0] += q_part[:, :, 0]
    base[:, 4, 3] += 1.2 * y
    arr = {"static_max": base.astype(np.float16),
           "static_q95": rng.standard_normal((N, 9, F)).astype(np.float16),
           "static_q05": rng.standard_normal((N, 9, F)).astype(np.float16),
           "velocity_q95": rng.standard_normal((N, 8, F)).astype(np.float16),
           "velocity_q05": rng.standard_normal((N, 8, F)).astype(np.float16),
           "label": y, "prompt_id": pid}
    d = os.path.join(tmp, mf)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "%s_phase2_features.npz" % ds), **arr)
    return y, pid, hard, rng


def fake_sequences(tmp, mf, ds, y, pid, rng, path=None, extra_per_answer=True):
    """Sequences file with question prompts, answers of different lengths, and input ids whose decoded text is the prompt."""
    import torch
    words = ["w%d" % i for i in range(40)] + ["q%d" % i for i in range(int(pid.max()) + 1)]
    idx = {w: i for i, w in enumerate(words)}
    ids, pls, texts = [], [], []
    for n in range(len(y)):
        prompt = ["Q:", "q%d" % pid[n], "w1", "A:"]
        for w in ("Q:", "A:"):
            idx.setdefault(w, len(idx))
        p = [idx[w] for w in prompt]
        ans_len = int(rng.integers(3, 15)) + (2 if y[n] else 0)
        ans = ["w%d" % k for k in rng.integers(0, 40, size=ans_len)]
        ids.append(torch.tensor(p + [idx[w] for w in ans]))
        pls.append(len(p))
        texts.append(" ".join(ans))
    out = path or os.path.join(tmp, mf, "%s_sequences_v1.pt" % ds)
    torch.save({"input_ids": ids, "prompt_len": pls, "prompt_id": pid.tolist(), "decoded_text": texts,
                "all_hallucination_flag": y.tolist()}, out)
    return {i: w for w, i in idx.items()}


def self_test():
    import tempfile
    import torch
    m = mods()
    s92, s93 = m["s92"], m["s93"]
    rng = np.random.default_rng(0)

    # 1. question-centred PCA: the basis comes from residuals around question means, so a question-level feature with
    #    huge variance does not take a direction
    N, K = 500, 10
    pid = np.repeat(np.arange(50), K)
    X = rng.standard_normal((N, 1, 12)).astype(np.float32)
    X[:, 0, 0] += (20 * rng.standard_normal(50)[pid]).astype(np.float32)
    R = question_residuals(X[:, 0], pid)
    assert abs(R.reshape(50, K, 12).mean(1)).max() < 1e-4
    assert R[:, 0].std() < 2.0 < X[:, 0, 0].std()
    shuffled = np.random.default_rng(1).permutation(N)
    assert np.allclose(question_residuals(X[:, 0][shuffled], pid[shuffled]), R[shuffled], atol=1e-4)
    print("  [PASS] question centring removes what the ten answers of a question share")

    # 2. scalars, joint text features, question-text decoding
    tok = FakeTok({i: w for i, w in enumerate(["a", "b", "c"])})
    seq = {"input_ids": [[0, 1, 2], [2, 1, 0]], "prompt_len": [2, 2]}
    pr = decode_prompts(seq, [0, 1], [5, 5], tok)
    assert pr == {5: "a b"}
    sc = scalar_features(["one two", ""], [5, 0], np.array([1.0, np.nan]))
    assert sc.shape == (2, 5) and sc[1, 2] == 1 and sc[1, 4] == 1 and sc[1, 3] == 1.0
    print("  [PASS] prompts are decoded once per question; empty answers and missing likelihoods are flagged")

    # 3. both run paths end to end on fake data, with a fake encoder and tokenizer (no download)
    global QA_CALIPERS, N_BOOT, MATH_CALIPERS
    keep = (s92.load_encoder, s92.encode, QA_CALIPERS, N_BOOT, MATH_CALIPERS)
    spec_keep = m["s44"].CONDITION_SPECS[CONDITION]
    grid_keep, lam_keep = s93.C_GRID, s93.LAMBDA_GRID
    import yaml as _yaml
    import transformers
    auto_keep = transformers.AutoTokenizer.from_pretrained
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "out")
    os.makedirs(out)
    mf, ds = "qwen-2.5-7b-instruct", "tydiqa_gp"
    try:
        y, pid2, _, r2 = fake_npz(tmp, mf, ds, n_q=80, F=20)
        vocab = fake_sequences(tmp, mf, ds, y, pid2, r2)
        nll = 0.4 + 0.5 * y + 0.3 * r2.standard_normal(len(y))
        m["s94"].save_nll(m["s94"].out_path(tmp, mf, ds), nll, np.full(len(y), 6), pid2, y, "x/y")
        s92.load_encoder = lambda: (FakeEncoderTok(), None)
        s92.encode = fake_encode
        transformers.AutoTokenizer.from_pretrained = lambda *a, **k: FakeTok(vocab)
        m["s44"].CONDITION_SPECS[CONDITION] = [("core", 2, 4), ("static", 2, 4), ("velocity", 2, 4)]
        s93.C_GRID, s93.LAMBDA_GRID = (1e-4, 1e-2, 1.0), (1e-2, 1.0, 100.0)
        N_BOOT = 60
        QA_CALIPERS = {"tight": (2.0, 0.5), "loose": (4.0, 1.0)}
        run_qa(ds, mf, tmp, out)
        res = json.load(open(os.path.join(out, "wqf_%s_%s.json" % (mf, ds))))
        assert res["complete"] and len(res["per_seed"]) == 5 and res["likelihoods"]
        A = res["summary"]["arms"]
        for need in ("flat_point__w", "flat_point__p", "flat_pair__w", "flat_fisher__w", "flat_fisher_class__w",
                     "flat_direction", "flat_twohead", "core_point__w", "core_pair__w", "qcpca_point__w",
                     "lotus_forest", "flat_forest", "text_tfidf__w", "text_encoder__w", "joint_encoder__w",
                     "joint_tfidf__w", "answer_length", "answer_nll"):
            assert need in A, need
        assert A["answer_nll"]["within_mean"] > 0.6          # the fake likelihood is informative
        mp = res["matched_pairs"]["tight"]
        assert mp["n_pairs_mean"] > 20 and mp["arms"], mp
        assert "flat_twohead_minus_flat_point__w" in res["summary"]["pairs"]
        assert "lotus_forest_minus_joint_tfidf__w" in res["summary"]["pairs"]
        assert -1 <= res["direction_diagnostics"][0]["cos_within_between"] <= 1
        print("  [PASS] a fake QA cell runs end to end with every agreed arm, text baseline and matched pairs")

        # the GSM8K path: a small state store in 77's format, built from fake token states
        math_root = os.path.join(tmp, "math", mf)
        st = os.path.join(math_root, "gsm8k_states")
        os.makedirs(st)
        y3, pid3, hard3, r3 = fake_npz(tmp, "m2", "gsm8k", n_q=80, F=20)
        N3 = len(y3)
        vocab3 = fake_sequences(tmp, mf, "gsm8k", y3, pid3, r3, path=os.path.join(math_root, "gsm8k_sequences_v1.pt"))
        transformers.AutoTokenizer.from_pretrained = lambda *a, **k: FakeTok(vocab3)
        Tn = r3.integers(4, 12, size=N3)
        off = np.concatenate([[0], np.cumsum(Tn)])
        np.save(os.path.join(st, "offsets.npy"), off)
        np.save(os.path.join(st, "prompt_id.npy"), pid3)
        np.save(os.path.join(st, "basis_question.npy"), np.zeros(N3, dtype=bool))
        np.save(os.path.join(st, "nll.npy"), 0.3 + 0.4 * y3 + 0.3 * r3.standard_normal(N3))
        tokens = r3.standard_normal((off[-1], 2, 8)).astype(np.float16)
        for n in range(N3):
            tokens[off[n]:off[n + 1], 0, 0] += 1.5 * y3[n]
        np.save(os.path.join(st, "tokens.npy"), tokens)
        src = np.load(os.path.join(tmp, "m2", "gsm8k_phase2_features.npz"))
        for a, b in (("core", "static_max"), ("q95", "static_q95"), ("q05", "static_q05"), ("v95", "velocity_q95"),
                     ("v05", "velocity_q05")):
            np.save(os.path.join(st, "lotus_%s.npy" % a), src[b].astype(np.float16))
        real_open = open
        cfg = _yaml.safe_load(real_open(os.path.join(HERE, "config.yaml")))
        cfg["math"]["out_dir"] = os.path.join(tmp, "math")
        keep_load = _yaml.safe_load
        _yaml.safe_load = lambda *a, **k: cfg
        MATH_CALIPERS = {"tight": (3.0, 0.5), "loose": (6.0, 1.0)}
        try:
            run_math(mf, "gsm8k", out)
        finally:
            _yaml.safe_load = keep_load
        r_math = json.load(open(os.path.join(out, "wqf_math_%s_gsm8k.json" % mf)))
        assert r_math["complete"] and r_math["kind"] == "math" and len(r_math["per_seed"]) == 5
        assert "mean_twohead_minus_mean_point__w" in r_math["summary"]["pairs"]
        print("  [PASS] a fake GSM8K store runs end to end (token means, flat PCA, text, matched pairs)")

        # 4. the rule evaluation on hand-made cells: keep, drop and undecided are reported as such
        def fake_cell(kind, gain, lo, loss, name):
            return {"kind": kind, "model_folder": "m", "dataset": name,
                    "summary": {"arms": {"lotus_forest": {"within_mean": 0.8, "pooled_mean": 0.85}, "answer_length": {"within_mean": 0.6, "pooled_mean": 0.6}},
                                "pairs": {("flat_twohead" if kind == "qa" else "mean_twohead") + "_minus_" + ("flat_point__w" if kind == "qa" else "mean_point__w"):
                                          {"within": {"difference": gain / 100, "interval": [lo / 100, 1], "units_a_ahead": 5},
                                           "pooled": {"difference": 0, "interval": [0, 0], "units_a_ahead": 0}},
                                          ("flat_twohead" if kind == "qa" else "mean_twohead") + "_minus_" + ("flat_point__p" if kind == "qa" else "mean_point__p"):
                                          {"pooled": {"difference": -loss / 100, "interval": [0, 0], "units_a_ahead": 0},
                                           "within": {"difference": 0, "interval": [0, 0], "units_a_ahead": 0}},
                                          "lotus_forest_minus_answer_length": {"within": {"difference": 0.2, "interval": [0.1, 0.3], "units_a_ahead": 5}}}},
                    "matched_pairs": {"tight": {"calipers": {"tokens": 1, "nll_sd": 0.1}, "n_pairs_mean": 100.0, "arms": {"flat_point__w": {"auroc": 0.62, "interval": [0.5, 0.7]}, "lotus_forest": {"auroc": 0.6, "interval": [0.5, 0.7]}}},
                                      "loose": {}}}
        keep_cells = [fake_cell("math", 3.0, 0.5, 1.0, "gsm8k")] + [fake_cell("qa", g, 0.2, 1.0, "qa%d" % i) for i, g in enumerate((1.5, 1.2, 0.2, 0.1))]
        r = apply_rules(keep_cells)
        assert r["keep_rule"]["verdict"] == "KEEP", r["keep_rule"]
        assert r["matched_rule"]["verdict"] == "NON-SURFACE SIGNAL"
        drop_cells = [fake_cell("math", 0.1, -0.5, 1.0, "gsm8k")] + [fake_cell("qa", 0.2, -0.3, 1.0, "qa%d" % i) for i in range(4)]
        assert apply_rules(drop_cells)["keep_rule"]["verdict"] == "DROP"
        mixed = [fake_cell("math", 3.0, 0.5, 4.0, "gsm8k")] + [fake_cell("qa", 1.5, 0.2, 4.0, "qa%d" % i) for i in range(4)]
        assert apply_rules(mixed)["keep_rule"]["verdict"] == "UNDECIDED"
        print("  [PASS] the rule evaluation reports KEEP, DROP and UNDECIDED on hand-made cells")
    finally:
        s92.load_encoder, s92.encode, QA_CALIPERS, N_BOOT, MATH_CALIPERS = keep
        m["s44"].CONDITION_SPECS[CONDITION] = spec_keep
        s93.C_GRID, s93.LAMBDA_GRID = grid_keep, lam_keep
        transformers.AutoTokenizer.from_pretrained = auto_keep
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--model_folder")
    p.add_argument("--math", action="store_true")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.summarize:
        summarize_all(a.out_dir)
        return
    if not a.model_folder:
        raise SystemExit("--model_folder is required (or --self-test / --summarize)")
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
