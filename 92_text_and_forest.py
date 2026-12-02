"""
92_text_and_forest.py -- the last two Wave 1 controls, on the paper's splits, CPU only.

CONTROL 1 -- TEXT ONLY. Could the wording of an answer alone do what the hidden-state detectors do?
Three readers that never see a hidden state. They read the answer text only, not the question:
  answer_length  words in the answer; the direction (longer = more suspicious, or less) is learned
                 on the training questions
  text_tfidf     TF-IDF of words and word pairs, vocabulary from the training answers only, then
                 logistic regression
  text_encoder   a frozen small sentence encoder (sentence-transformers/all-MiniLM-L6-v2: mean of
                 its last-layer token outputs over at most 256 tokens, cut from the LEFT so the end
                 of a long answer survives), then logistic regression
  Both text regressions pick C from {0.01, 0.1, 1, 10} by 3-fold cross-validation over whole
  training questions. The hidden-state readers keep the paper's untuned settings, so any doubt
  favours the wording.

CONTROL 2 -- FOREST AGAINST LINEAR. In Wave 1, LOTUS with its forest led on the pooled score and
flat PCA with logistic regression led on the within-question score, by 1-2 points, with no
intervals. This puts intervals on it:
  lotus_forest   Tucker-2 core (896) + forest            -- the paper's method, as reported
  flat_forest    flat PCA (896) + the same forest
  flat_linear    flat PCA (896) + logistic regression    -- as in 61 and 91
  flat_forest and flat_linear share their features, so their difference is the classifier alone.

GSM8K (--math): the same arms on 78's five folds of whole questions (seed 0), plus mean_linear (91's
probe on each answer's mean token state) and answer_nll. Folds play the role of seeds below, so the
GSM8K numbers are means over folds and can differ from 78 and 91 in the third decimal.

INTERVALS. 95% question bootstrap (2000 draws) of the difference averaged over the 5 seeds. A draw
resamples whole questions once and reweights every seed's test set by that same draw, so a question
that sits in several seeds' test sets is still one unit. The fitted models stay fixed.

DECISION RULES (fixed before the run; "settings" = the 4 QA cells and GSM8K):
  text only -- within question, LOTUS against the better of the two text readers:
    wording explains it   text reader within 2 points of LOTUS, or ahead, in >= 3 of 5 settings
    hidden states add     LOTUS ahead by >= 5 points, interval above 0, in >= 4 of 5 settings
    otherwise             report the numbers; no claim either way
  forest against linear -- flat_linear minus lotus_forest, in the 4 QA cells:
    different winners     within interval above 0 AND pooled interval below 0, in >= 3 of 4
    weaker form           within interval above 0 in >= 3 of 4; pooled level or forest ahead
    drop                  within interval includes 0 in 2 or more of the 4

Writes results/text_and_forest/tf_<model>_<dataset>.json ("complete": true goes in last) and a
_scores.npz beside it with every test score, so later comparisons need no refit.

Usage:
  python 92_text_and_forest.py --self-test
  python 92_text_and_forest.py --dataset tydiqa_gp --model_folder qwen-2.5-7b-instruct
  python 92_text_and_forest.py --math --model_folder qwen-2.5-7b-instruct
  python 92_text_and_forest.py --fetch-encoder     only download the encoder into the HF cache
"""

import argparse
import importlib.util
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "results", "text_and_forest")
CONDITION = "triple_concat"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_MAX_TOKENS = 256
C_GRID = (0.01, 0.1, 1.0, 10.0)
N_BOOT = 2000

HIDDEN_ARMS = ("lotus_forest", "flat_forest", "flat_linear")
TEXT_ARMS = ("text_tfidf", "text_encoder", "answer_length")
QA_ARMS = HIDDEN_ARMS + TEXT_ARMS
MATH_ARMS = QA_ARMS + ("mean_linear", "answer_nll")
PAIRS = (("flat_linear", "flat_forest"), ("flat_linear", "lotus_forest"),
         ("lotus_forest", "text_encoder"), ("lotus_forest", "text_tfidf"),
         ("flat_linear", "text_encoder"), ("flat_linear", "text_tfidf"))
MATH_PAIRS = PAIRS + (("mean_linear", "lotus_forest"), ("mean_linear", "text_encoder"))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def mods():
    if not _mods:
        s61 = _load("s61", "61_flatten_control.py")
        _mods.update({"s61": s61, "s26": s61.mods()["s26"], "s44": s61.mods()["s44"],
                      "s78": _load("s78", "78_math_same_question.py")})
    return _mods


# ---------------------------------------------------------------------------------------------
# hidden-state readers: 61's reductions and 26's classifiers, unchanged
# ---------------------------------------------------------------------------------------------

def hidden_arms(feats, spec, y, tr, te, seed):
    m = mods()
    Z = m["s61"].build("hosvd", feats, spec, tr, seed)
    out = {"lotus_forest": m["s26"].fit_eval("RF", Z[tr], y[tr], Z[te], seed)}
    del Z
    F = m["s61"].build("flat_pca", feats, spec, tr, seed)
    out["flat_forest"] = m["s26"].fit_eval("RF", F[tr], y[tr], F[te], seed)
    out["flat_linear"] = m["s26"].fit_eval("LR", F[tr], y[tr], F[te], seed)
    return out


# ---------------------------------------------------------------------------------------------
# text-only readers
# ---------------------------------------------------------------------------------------------

def word_count(texts):
    return np.asarray([len(str(t).split()) for t in texts], dtype=np.float64)[:, None]


def lr_tuned(Xtr, ytr, gtr, Xte, seed, scale):
    """Logistic regression with C chosen by 3-fold CV over whole training questions (pooled AUROC).
    Returns (test scores, chosen C)."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    folds = list(GroupKFold(n_splits=3).split(np.zeros(len(ytr)), ytr, groups=gtr))
    clf = LogisticRegressionCV(Cs=list(C_GRID), cv=folds, scoring="roc_auc",
                               class_weight="balanced", max_iter=3000, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.decision_function(Xte), float(np.ravel(clf.C_)[0])


def fit_tfidf(train_texts):
    """Words and word pairs seen in at least two training answers. Single characters are kept,
    so a digit counts as a word."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                          token_pattern=r"(?u)\b\w+\b")
    return vec, vec.fit_transform(train_texts)


def text_arms(texts, E, L, y, pid, tr, te, seed):
    """texts: every answer; E: frozen encoder vectors; L: word counts. Fits on tr, scores te."""
    s26 = mods()["s26"]
    vec, Xtr = fit_tfidf([texts[i] for i in tr])
    Xte = vec.transform([texts[i] for i in te])
    out = {}
    out["text_tfidf"], c_tfidf = lr_tuned(Xtr, y[tr], pid[tr], Xte, seed, scale=False)
    out["text_encoder"], c_enc = lr_tuned(E[tr], y[tr], pid[tr], E[te], seed, scale=True)
    out["answer_length"] = s26.fit_eval("LR", L[tr], y[tr], L[te], seed)
    return out, {"tfidf_C": c_tfidf, "tfidf_vocabulary": int(len(vec.vocabulary_)),
                 "encoder_C": c_enc}


def load_encoder(attempts=3, wait=30):
    from transformers import AutoModel, AutoTokenizer
    last = None
    for k in range(attempts):
        try:
            return AutoTokenizer.from_pretrained(ENCODER), AutoModel.from_pretrained(ENCODER)
        except Exception as e:   # network blip or a download race on the shared cache
            last = e
            print("    encoder load failed (%s: %s), attempt %d of %d"
                  % (type(e).__name__, str(e)[:200], k + 1, attempts), flush=True)
            if k + 1 < attempts:
                time.sleep(wait)
    raise SystemExit("could not load %s (%r). Fetch it once from a node with internet access: "
                     "python 92_text_and_forest.py --fetch-encoder" % (ENCODER, last))


def check_keeps_end(tok, max_tokens, probe=("first", "middle", "last")):
    """A long answer must keep its END after truncation. Checked on the real tokenizer at run time,
    because how this is set has moved between library versions."""
    text = " ".join([probe[0]] + [probe[1]] * (2 * max_tokens) + [probe[2]])
    full = tok(text, truncation=False)["input_ids"]
    cut = tok(text, truncation=True, max_length=max_tokens)["input_ids"]
    if len(cut) != max_tokens or cut[-2] != full[-2] or cut[1] == full[1]:
        raise SystemExit("the tokenizer does not cut long answers from the left; refusing to encode")


def encode(texts, tok, model, max_tokens=ENCODER_MAX_TOKENS, batch=64,
           probe=("first", "middle", "last")):
    """One unit-length vector per text: the mean of the encoder's last-layer outputs over the real
    tokens (the sentence-transformers recipe for this model). A text longer than max_tokens keeps
    its END, because the tokenizer cuts from the left (checked before encoding)."""
    import torch
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    tok.truncation_side = "left"
    check_keeps_end(tok, max_tokens, probe)
    model.eval()
    texts = [str(t) for t in texts]
    order = np.argsort([len(t) for t in texts], kind="stable")   # similar lengths share a batch
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(texts), batch):
            idx = order[a:a + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=max_tokens, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out[idx] = torch.nn.functional.normalize(e, dim=1).numpy()
    return out


def load_texts(data_dir, model_folder, dataset, y, pid):
    """Answer texts in the feature file's row order. Refuses if the two files' rows do not line up."""
    import torch
    seq = torch.load(os.path.join(data_dir, model_folder, "%s_sequences_v1.pt" % dataset),
                     weights_only=False)
    texts = [str(t) for t in seq["decoded_text"]]
    pid_seq = np.asarray(seq["prompt_id"], dtype=np.int64)
    if len(texts) != len(y) or not np.array_equal(pid_seq, np.asarray(pid, dtype=np.int64)):
        raise SystemExit("the sequences file and the feature file disagree on their rows (%d vs %d "
                         "answers, or a different question order); refusing to pair texts with "
                         "features" % (len(texts), len(y)))
    y_seq = np.asarray([int(v) for v in seq["all_hallucination_flag"]])
    n_diff = int((y_seq != np.asarray(y)).sum())
    if n_diff:
        print("    note: %d labels differ between the sequences file and the feature file; the "
              "feature file's labels are used, as in every hidden-state result" % n_diff, flush=True)
    return texts, n_diff


# ---------------------------------------------------------------------------------------------
# metrics and the question bootstrap
# ---------------------------------------------------------------------------------------------

def metrics(c, s, y, pid):
    wp = c["within_prompt_auroc"](s, y, pid)
    return {"pooled_auroc": float(c["pooled_auroc"](s, y)),
            "within_auroc": wp["within_prompt_auroc"], "n_pairs": wp["n_pairs"]}


def pooled_auroc_draws(s, y, qidx, counts):
    """Pooled AUROC (ties count half), once per row of counts. Every answer carries the count of its
    question in that draw; qidx gives each answer's column in counts."""
    s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
    r = np.unique(s, return_inverse=True)[1].ravel()
    U = int(r.max()) + 1
    pos, neg = y == 1, y == 0
    out = np.full(len(counts), np.nan)
    for b in range(len(counts)):
        w = counts[b, qidx]
        P = np.bincount(r[pos], weights=w[pos], minlength=U)
        N = np.bincount(r[neg], weights=w[neg], minlength=U)
        den = P.sum() * N.sum()
        if den > 0:
            out[b] = float((P * (np.cumsum(N) - 0.5 * N)).sum() / den)
    return out


class QuestionDraws:
    """Bootstrap draws of whole questions, shared by every arm, seed and pair, so every difference
    is paired. counts[b, k] is how often question k is drawn in draw b."""

    def __init__(self, pid, n_boot, seed, counts=None):
        self.questions = np.unique(np.asarray(pid))
        Q = len(self.questions)
        if counts is None:
            counts = np.random.default_rng(seed).multinomial(Q, np.full(Q, 1.0 / Q), size=n_boot)
        self.counts = np.asarray(counts, dtype=np.float64)

    def column(self, pid):
        pid = np.asarray(pid)
        k = np.searchsorted(self.questions, pid)
        if k.max(initial=0) >= len(self.questions) or not np.array_equal(self.questions[k], pid):
            raise ValueError("a question id outside the bootstrap set")
        return k

    def pooled(self, s, y, pid):
        return pooled_auroc_draws(s, y, self.column(pid), self.counts)

    def within(self, s, y, pid):
        st = mods()["s78"].same_question_stats(s, y, pid)
        C = self.counts[:, self.column(st["questions"])]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (C @ st["higher"][:, 0]) / (C @ st["pairs"][:, 0])


def score_unit(c, draws, S, arms, yt, pt):
    """Point metrics and bootstrap draws of every arm on one seed's (or fold's) test answers.
    S[arm] holds that unit's test scores, aligned with yt and pt."""
    point, boot = {}, {}
    for a in arms:
        point[a] = metrics(c, S[a], yt, pt)
        boot[a] = {"pooled": draws.pooled(S[a], yt, pt), "within": draws.within(S[a], yt, pt)}
    return point, boot


def summarize(points, boots, arms, pairs):
    """points, boots: one entry per seed (or fold). Pair differences are a minus b."""
    out = {"units": len(points), "arms": {}, "pairs": {}}
    for a in arms:
        out["arms"][a] = {"pooled_mean": float(np.mean([p[a]["pooled_auroc"] for p in points])),
                          "within_mean": float(np.mean([p[a]["within_auroc"] for p in points]))}
    for a, b in pairs:
        entry = {}
        for key in ("pooled", "within"):
            per_unit = [p[a][key + "_auroc"] - p[b][key + "_auroc"] for p in points]
            d = np.mean([bt[a][key] - bt[b][key] for bt in boots], axis=0)
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            entry[key] = {"difference": float(np.mean(per_unit)), "interval": [float(lo), float(hi)],
                          "units_a_ahead": int(sum(v > 0 for v in per_unit))}
        out["pairs"]["%s_minus_%s" % (a, b)] = entry
    return out


def print_summary(summary, title, arms, pairs, unit_name):
    print("\n  SUMMARY %s (AUROC, means over %d %s; [95%% question-bootstrap interval])"
          % (title, summary["units"], unit_name))
    for a in arms:
        s = summary["arms"][a]
        print("    %-14s pooled %.4f   within %.4f" % (a, s["pooled_mean"], s["within_mean"]))
    for a, b in pairs:
        e = summary["pairs"]["%s_minus_%s" % (a, b)]
        print("    %-29s pooled %+.4f [%+.4f, %+.4f]   within %+.4f [%+.4f, %+.4f]"
              % ("%s - %s" % (a, b), e["pooled"]["difference"], e["pooled"]["interval"][0],
                 e["pooled"]["interval"][1], e["within"]["difference"],
                 e["within"]["interval"][0], e["within"]["interval"][1]), flush=True)


def write_outputs(stem, arrays, payload):
    s61 = mods()["s61"]
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    s61._retry_os(lambda: np.savez_compressed(stem + "_scores.npz", **arrays),
                  "writing %s_scores.npz" % stem)
    payload["complete"] = True
    s61._write_result(stem + ".json", payload)


# ---------------------------------------------------------------------------------------------
# QA cells
# ---------------------------------------------------------------------------------------------

def run_qa(dataset, model_folder, data_dir, out_dir):
    import methods.base as B
    m = mods()
    c = B.canonical()
    spec = m["s44"].CONDITION_SPECS[CONDITION]
    t0 = time.time()
    tok, enc = load_encoder()          # first, so a missing download fails in seconds
    feats, y, pid, is_known = m["s44"].load_new_dataset(dataset, data_dir, model_folder,
                                                        condition=CONDITION)
    y, pid = np.asarray(y, dtype=int), np.asarray(pid)
    texts, n_label_diff = load_texts(data_dir, model_folder, dataset, y, pid)
    n = len(y)
    print("  [%s/%s] %d answers, %d questions, %.1f%% hallucinated (%.0fs)"
          % (model_folder, dataset, n, len(np.unique(pid)), 100 * y.mean(), time.time() - t0),
          flush=True)
    E = encode(texts, tok, enc)
    L = word_count(texts)
    print("    encoded %d answers with %s (%.0fs)" % (n, ENCODER, time.time() - t0), flush=True)

    draws = QuestionDraws(pid, N_BOOT, seed=0)
    points, boots, per_seed, saved = [], [], [], {}
    for seed in c["seeds"]:
        tr, te = c["question_split"](is_known, pid, n, seed)
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        S = hidden_arms(feats, spec, y, tr, te, seed)
        T, notes = text_arms(texts, E, L, y, pid, tr, te, seed)
        S.update(T)
        point, boot = score_unit(c, draws, S, QA_ARMS, y[te], pid[te])
        points.append(point)
        boots.append(boot)
        per_seed.append(dict(point, seed=int(seed), notes=notes))
        saved["seed%d_rows" % seed] = te
        for a in QA_ARMS:
            saved["seed%d_%s" % (seed, a)] = np.asarray(S[a], dtype=np.float64)
        print("    seed %-3d " % seed + " | ".join(
            "%s %.4f/%.4f" % (a, point[a]["pooled_auroc"], point[a]["within_auroc"])
            for a in QA_ARMS) + "  (%.0fs)" % (time.time() - t0), flush=True)

    summary = summarize(points, boots, QA_ARMS, PAIRS)
    print_summary(summary, "%s/%s" % (model_folder, dataset), QA_ARMS, PAIRS, "seeds")
    write_outputs(os.path.join(out_dir, "tf_%s_%s" % (model_folder, dataset)), saved, {
        "dataset": dataset, "model_folder": model_folder, "condition": CONDITION,
        "protocol": "question-level split (paper protocol), 5 seeds",
        "encoder": ENCODER, "encoder_max_tokens": ENCODER_MAX_TOKENS, "C_grid": list(C_GRID),
        "n_boot": N_BOOT, "labels_differing_from_sequences_file": n_label_diff,
        "summary": summary, "per_seed": per_seed, "elapsed_seconds": round(time.time() - t0, 1)})


# ---------------------------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------------------------

def run_math(model_folder, dataset, out_dir, seed=0, n_folds=5):
    import torch
    import yaml
    import methods.base as B
    m = mods()
    s78, s26 = m["s78"], m["s26"]
    c = B.canonical()
    t0 = time.time()
    tok, enc = load_encoder()          # first, so a missing download fails in seconds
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
    y, pid = y_all[keep], pid_all[keep]
    texts = [str(seq["decoded_text"][i]) for i in keep]
    nll = np.asarray(np.load(os.path.join(d, "nll.npy")), dtype=np.float64)[keep]
    A = s78.answer_means(np.load(os.path.join(d, "tokens.npy"), mmap_mode="r"), offsets, keep)
    feats = s78.load_lotus(d, keep)
    spec = m["s44"].CONDITION_SPECS[CONDITION]
    print("  [%s/%s] %d answers kept, %d questions, %.1f%% wrong (%.0fs)"
          % (model_folder, dataset, len(y), len(np.unique(pid)), 100 * y.mean(),
             time.time() - t0), flush=True)
    E = encode(texts, tok, enc)
    L = word_count(texts)
    print("    encoded %d answers with %s (%.0fs)" % (len(y), ENCODER, time.time() - t0), flush=True)

    fold, _ = s78.question_folds(pid, y, n_folds, seed)
    draws = QuestionDraws(pid, N_BOOT, seed=0)
    full = {a: np.full(len(y), np.nan) for a in MATH_ARMS}
    points, boots, per_fold = [], [], []
    for f in range(n_folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        S = hidden_arms(feats, spec, y, tr, te, seed)
        T, notes = text_arms(texts, E, L, y, pid, tr, te, seed)
        S.update(T)
        S["mean_linear"] = s26.fit_eval("LR", A[tr], y[tr], A[te], seed)
        S["answer_nll"] = nll[te]
        for a in MATH_ARMS:
            full[a][te] = S[a]
        point, boot = score_unit(c, draws, S, MATH_ARMS, y[te], pid[te])
        points.append(point)
        boots.append(boot)
        per_fold.append(dict(point, fold=int(f), notes=notes))
        print("    fold %d " % f + " | ".join(
            "%s %.4f/%.4f" % (a, point[a]["pooled_auroc"], point[a]["within_auroc"])
            for a in MATH_ARMS) + "  (%.0fs)" % (time.time() - t0), flush=True)

    summary = summarize(points, boots, MATH_ARMS, MATH_PAIRS)
    print_summary(summary, "%s/%s" % (model_folder, dataset), MATH_ARMS, MATH_PAIRS, "folds")
    saved = dict({a: full[a] for a in MATH_ARMS}, fold=fold, keep=keep)
    write_outputs(os.path.join(out_dir, "tf_math_%s_%s" % (model_folder, dataset)), saved, {
        "dataset": dataset, "model_folder": model_folder, "condition": CONDITION,
        "protocol": "78's %d folds of whole questions, seed %d" % (n_folds, seed),
        "encoder": ENCODER, "encoder_max_tokens": ENCODER_MAX_TOKENS, "C_grid": list(C_GRID),
        "n_boot": N_BOOT, "summary": summary, "per_fold": per_fold,
        "elapsed_seconds": round(time.time() - t0, 1)})


# ---------------------------------------------------------------------------------------------
# self-test (no network, no cluster data)
# ---------------------------------------------------------------------------------------------

def self_test():
    import tempfile
    import torch
    import methods.base as B
    c = B.canonical()
    rng = np.random.default_rng(0)

    # 1. every question drawn once: both bootstrap metrics equal the canonical AUROCs, ties included
    Q, K = 60, 10
    pid = np.repeat(np.arange(Q) * 7 + 3, K)              # ids need not run 0..Q-1
    y = (rng.uniform(size=Q * K) < 0.4).astype(int)
    s = np.round(rng.normal(size=Q * K) + 0.8 * y, 1)      # rounding makes ties
    once = QuestionDraws(pid, 1, 0, counts=np.ones((1, Q)))
    assert abs(once.pooled(s, y, pid)[0] - c["pooled_auroc"](s, y)) < 1e-12
    assert abs(once.within(s, y, pid)[0]
               - c["within_prompt_auroc"](s, y, pid)["within_prompt_auroc"]) < 1e-12
    print("  [PASS] with every question drawn once, both bootstrap metrics equal the canonical AUROCs")

    # 2. a question drawn twice counts exactly like its answers duplicated
    twice = np.ones((1, Q))
    twice[0, 5] = 2
    rows = np.r_[np.arange(Q * K), np.flatnonzero(pid == pid[5 * K])]
    got = QuestionDraws(pid, 1, 0, counts=twice).pooled(s, y, pid)[0]
    assert abs(got - c["pooled_auroc"](s[rows], y[rows])) < 1e-12
    print("  [PASS] a question drawn twice counts like its answers duplicated")

    # 3. paired, seed-averaged differences over overlapping test sets
    draws = QuestionDraws(pid, 500, 1)
    good = s + 1.5 * y
    points, boots = [], []
    for u in range(3):
        r = np.flatnonzero((pid // 7) % 3 != u)            # three overlapping test sets
        pt, bt = score_unit(c, draws, {"good": good[r], "base": s[r]}, ("good", "base"),
                            y[r], pid[r])
        points.append(pt)
        boots.append(bt)
    e = summarize(points, boots, ("good", "base"), (("good", "base"),))["pairs"]["good_minus_base"]
    for key in ("pooled", "within"):
        per = np.mean([p["good"][key + "_auroc"] - p["base"][key + "_auroc"] for p in points])
        assert abs(e[key]["difference"] - per) < 1e-12
        assert e[key]["interval"][0] > 0 and e[key]["units_a_ahead"] == 3, (key, e[key])
    print("  [PASS] a clearly better scorer gets a seed-averaged interval above 0 (pooled %+.3f "
          "[%+.3f, %+.3f])" % (e["pooled"]["difference"], e["pooled"]["interval"][0],
                               e["pooled"]["interval"][1]))

    # 4. text readers: vocabulary from training answers only; a label word is found, noise is not
    words = ["w%d" % i for i in range(30)]

    def make_texts(signal):
        out = []
        for i in range(Q * K):
            t = " ".join(rng.choice(words, size=6))
            out.append(t + ((" zebra" if y[i] else " apple") if signal else ""))
        return out
    tr, te = np.flatnonzero(pid < 3 + 7 * 40), np.flatnonzero(pid >= 3 + 7 * 40)
    texts = make_texts(True)
    texts[te[0]] += " onlyintest"
    texts[te[1]] += " onlyintest"
    vec, _ = fit_tfidf([texts[i] for i in tr])
    assert "onlyintest" not in vec.vocabulary_
    E = rng.normal(size=(Q * K, 8)).astype(np.float32)
    T, notes = text_arms(texts, E, word_count(texts), y, pid, tr, te, 0)
    assert c["pooled_auroc"](T["text_tfidf"], y[te]) > 0.95, notes
    noise = make_texts(False)
    T0, _ = text_arms(noise, E, word_count(noise), y, pid, tr, te, 0)
    for a in TEXT_ARMS:
        v = c["pooled_auroc"](T0[a], y[te])
        assert 0.3 < v < 0.7, (a, v)
    print("  [PASS] TF-IDF learns from training answers only; it finds a label word and not noise")

    # 5. encoder: padding never leaks into an answer's vector; a long answer keeps its end.
    #    A word-level tokenizer built in place, because building a BERT tokenizer from a bare
    #    vocab file silently maps every word to [UNK] in transformers 5.
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + words)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]")
    torch.manual_seed(0)
    model = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, intermediate_size=32,
                                 max_position_embeddings=64))
    probe = ("w1", "w2", "w3")
    alone = encode(["w1 w2 w3"], tok, model, max_tokens=48, probe=probe)
    mixed = encode([" ".join(words * 2), "w1 w2 w3"], tok, model, max_tokens=48, probe=probe)
    assert alone.shape == (1, 16) and np.allclose(alone[0], mixed[1], atol=1e-5)
    a1 = encode(["w1 w2 w3 w4 w5 w6 w7 w8"], tok, model, max_tokens=6, probe=probe)
    a2 = encode(["w9 w9 w9 w9 w5 w6 w7 w8"], tok, model, max_tokens=6, probe=probe)
    a3 = encode(["w1 w2 w3 w4 w5 w6 w7 w9"], tok, model, max_tokens=6, probe=probe)
    assert np.allclose(a1, a2, atol=1e-6) and not np.allclose(a1, a3, atol=1e-3)
    tok.truncation_side = "right"
    try:
        check_keeps_end(tok, 6, probe)
        raise AssertionError("a tokenizer that cuts from the right was accepted")
    except SystemExit:
        pass
    print("  [PASS] the encoder ignores padding and keeps the end of a long answer")

    # 6. texts are paired with feature rows only when the question ids line up
    data = tempfile.mkdtemp()
    os.makedirs(os.path.join(data, "m"))
    torch.save({"decoded_text": texts, "prompt_id": pid.tolist(),
                "all_hallucination_flag": y.tolist()}, os.path.join(data, "m", "ds_sequences_v1.pt"))
    got_texts, n_diff = load_texts(data, "m", "ds", y, pid)
    assert got_texts == texts and n_diff == 0
    try:
        load_texts(data, "m", "ds", y, pid[::-1])
        raise AssertionError("misaligned rows were accepted")
    except SystemExit:
        pass
    print("  [PASS] answer texts are refused when their rows do not line up with the features")

    # 7. the hidden-state arms are 61's reductions with 26's classifiers, unchanged
    n = 150
    hp = np.repeat(np.arange(15), 10)
    hy = (rng.uniform(size=n) < 0.4).astype(int)
    feats = {"core": rng.normal(size=(n, 9, 30)).astype(np.float32),
             "static": rng.normal(size=(n, 9, 40)).astype(np.float32),
             "velocity": rng.normal(size=(n, 8, 40)).astype(np.float32)}
    feats["core"][:, :, 0] += 2.0 * hy[:, None]
    spec = [("core", 5, 6), ("static", 5, 6), ("velocity", 4, 6)]
    htr, hte = np.flatnonzero(hp < 10), np.flatnonzero(hp >= 10)
    H = hidden_arms(feats, spec, hy, htr, hte, 0)
    m = mods()
    Z = m["s61"].build("hosvd", feats, spec, htr, 0)
    assert np.array_equal(m["s26"].fit_eval("RF", Z[htr], hy[htr], Z[hte], 0), H["lotus_forest"])
    assert all(len(H[a]) == len(hte) and np.isfinite(H[a]).all() for a in HIDDEN_ARMS)
    print("  [PASS] lotus_forest is 61's Tucker-2 core with 26's forest, unchanged")
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--fetch-encoder", action="store_true",
                   help="download the encoder into the Hugging Face cache, then stop")
    p.add_argument("--dataset")
    p.add_argument("--model_folder")
    p.add_argument("--math", action="store_true", help="GSM8K instead of a QA cell")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.fetch_encoder:
        _, model = load_encoder()
        print("encoder ready: %s (%d dimensions)" % (ENCODER, model.config.hidden_size))
        return
    if not a.model_folder:
        raise SystemExit("--model_folder is required (or --self-test / --fetch-encoder)")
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
