"""
93_tuned_readers.py -- linear readers whose regularisation is chosen by inner cross-validation.

Shared by 95 (why Tucker-2 loses to flat PCA) and 96 (within-question training). Reads no cluster data.

WHY THIS FILE EXISTS. In Wave 1 every linear reader of the hidden states used logistic regression at
the default C = 1, untuned. The one dense reader that was tuned chose the strongest setting on its
grid in 25 of 25 runs, so C = 1 may be far too weak for several hundred standardised features and a
few hundred questions, and the grid itself was too narrow. Here every reader is tuned the same way, on
a wide grid, and says when its choice is the first or last value ("edge").
  weak_end    the least regularised value on the grid was best; the best value may lie beyond it, so do not read
              the result as that reader's best. (Wave 1's text encoder always chose 0.01, the *strongest* value on
              a grid that stopped before the limit, which is the other kind of trouble.)
  limit_end   the most regularised value was best. At that end the fitted direction is already the limit: for
              logistic regression the plain class-mean or same-question difference, for Fisher the unfitted
              direction. The reader prefers no fitting. That is an answer, not a boundary problem.

HOW A READER IS TUNED. Three folds of whole training questions. Every setting is scored on the
held-out fold by the within-question AUROC and by the pooled AUROC. The setting with the best mean
score is refitted on all training questions and scored on the test answers, once per criterion:
    "within"   the setting chosen for the within-question score
    "pooled"   the setting chosen for the pooled score
Nothing is ever chosen on test answers.

READERS (higher score = more likely wrong)
    point_path    logistic regression on single answers, balanced classes
    pair_path     logistic loss on wrong-minus-right differences within a question; no intercept;
                  every question with both outcomes counts equally
    fisher_path   (S + lambda * tau * I)^-1 delta, tau = trace(S) / width.
                  kind "question": S is the covariance of answers around their question's mean and
                  delta the average within-question wrong-minus-right difference; lambda to infinity
                  gives the unfitted same-question direction.
                  kind "class": S is the covariance around the class means, delta the class-mean gap.
    two_head      pair score plus gamma times the point score, gamma chosen the same way

  python 93_tuned_readers.py --self-test
  python 93_tuned_readers.py --simulate        the three simulated worlds quoted in the record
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

C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
GAMMA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
N_INNER = 3
MAX_ITER = 3000


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def within_pairs(y, pid):
    """91's pairs: (wrong row, right row) for every pair of answers to the same question."""
    if "s91" not in _mods:
        _mods["s91"] = _load("s91", "91_within_question.py")
    return _mods["s91"].within_pairs(y, pid)


def canonical():
    import methods.base as B
    return B.canonical()


# ---------------------------------------------------------------------------------------------
# paths: one fit per grid value, in ascending order, returning scores for the held-out rows
# ---------------------------------------------------------------------------------------------

def standardise(Xtr, Xother):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xother)


def point_path(Ztr, ytr, ptr, Zval, grid, seed):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(class_weight="balanced", max_iter=MAX_ITER, warm_start=True,
                             random_state=seed, C=grid[0])
    out = []
    for C in grid:
        clf.set_params(C=C)
        clf.fit(Ztr, ytr)
        out.append(clf.decision_function(Zval))
    return out


def pair_design(Ztr, ytr, ptr, seed):
    """Differences (wrong minus right) with random signs, so both classes exist and each pair enters
    once. The loss of a flipped pair with its flipped label is the loss of the pair itself."""
    w, r = within_pairs(ytr, ptr)
    _, inv, cnt = np.unique(ptr[w], return_inverse=True, return_counts=True)
    wt = 1.0 / cnt[inv]
    wt *= len(wt) / wt.sum()
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=len(w))
    sign[0], sign[1] = 1.0, -1.0          # both classes present whatever the draw
    X = (Ztr[w] - Ztr[r]) * sign[:, None]
    return X, (sign > 0).astype(int), wt


def pair_path(Ztr, ytr, ptr, Zval, grid, seed):
    from sklearn.linear_model import LogisticRegression
    X, lab, wt = pair_design(Ztr, ytr, ptr, seed)
    clf = LogisticRegression(fit_intercept=False, max_iter=MAX_ITER, warm_start=True, C=grid[0])
    out = []
    for C in grid:
        clf.set_params(C=C)
        clf.fit(X, lab, sample_weight=wt)
        out.append(np.asarray(Zval @ clf.coef_.ravel()))
    return out


def question_stats(Ztr, ytr, ptr):
    """Residuals around each question's mean, and the average over questions with both outcomes of
    (mean wrong - mean right)."""
    q, inv = np.unique(ptr, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((len(q), Ztr.shape[1]))
    np.add.at(sums, inv, Ztr)
    n_q = np.bincount(inv)
    R = Ztr - (sums / n_q[:, None])[inv]
    diffs = []
    for k in range(len(q)):
        rows = np.flatnonzero(inv == k)
        w, r = rows[ytr[rows] == 1], rows[ytr[rows] == 0]
        if len(w) and len(r):
            diffs.append(Ztr[w].mean(0) - Ztr[r].mean(0))
    if not diffs:
        raise ValueError("no training question has both a right and a wrong answer")
    return R, np.mean(diffs, axis=0), len(q)


def fisher_solve(S, delta, grid, Zval):
    e, V = np.linalg.eigh(S)
    e = np.maximum(e, 0.0)
    tau = float(e.mean())
    u = V.T @ delta
    return [np.asarray(Zval @ (V @ (u / (e + lam * tau + 1e-12)))) for lam in grid]


def fisher_path(Ztr, ytr, ptr, Zval, grid, seed, kind="question"):
    Ztr = np.asarray(Ztr, dtype=np.float64)
    Zval = np.asarray(Zval, dtype=np.float64)
    if kind == "question":
        R, delta, n_q = question_stats(Ztr, ytr, ptr)
        S = R.T @ R / max(len(Ztr) - n_q, 1)
    elif kind == "class":
        m1, m0 = Ztr[ytr == 1].mean(0), Ztr[ytr == 0].mean(0)
        R = Ztr - np.where((ytr == 1)[:, None], m1, m0)
        S = R.T @ R / max(len(Ztr) - 2, 1)
        delta = m1 - m0
    else:
        raise ValueError(kind)
    return fisher_solve(S, delta, grid, Zval)


def fisher_question(Ztr, ytr, ptr, Zval, grid, seed):
    return fisher_path(Ztr, ytr, ptr, Zval, grid, seed, "question")


def fisher_class(Ztr, ytr, ptr, Zval, grid, seed):
    return fisher_path(Ztr, ytr, ptr, Zval, grid, seed, "class")


# which end of each grid is the most regularised: C grids ascend, so the first value; shrinkage grids ascend, so the last
point_path.strong_end = "first"
pair_path.strong_end = "first"
fisher_question.strong_end = "last"
fisher_class.strong_end = "last"


# ---------------------------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------------------------

def grouped_folds(pid, n=N_INNER):
    from sklearn.model_selection import GroupKFold
    return [(a, b) for a, b in GroupKFold(n_splits=n).split(np.zeros(len(pid)), groups=pid)]


def score_pair(c, s, y, pid):
    w = c["within_prompt_auroc"](s, y, pid)["within_prompt_auroc"]
    p = c["pooled_auroc"](s, y)
    return (np.nan if p is None else float(p)), (np.nan if w is None else float(w))


def edge_of(index, grid, strong="first"):
    """'' inside the grid; at an end, 'limit_end' when that end is the most regularised and 'weak_end' when it is the
    least. strong says which end is the most regularised: 'first' for a C grid in ascending order, 'last' for the
    shrinkage grid of the Fisher readers."""
    if 0 < index < len(grid) - 1:
        return ""
    at = "first" if index == 0 else "last"
    return "limit_end" if at == strong else "weak_end"


def tuned(path, grid, Xtr, ytr, ptr, Xte, c, seed=0, scale=True, transform=None):
    """transform(Xfit, Xother) -> (Zfit, Zother) is fitted on the first argument only and applied inside
    every fold and for the final fit. It defaults to standardise (scale=True) or to nothing (scale=False).
    Tunes one reader. Returns
       {"within": {"scores", "value", "edge", "oof"}, "pooled": {...}, "curve": {...}}
    scores: the test answers' scores at the setting chosen by that criterion; oof: the same setting's
    held-out scores of the training rows (each from a fold fitted without it), used by two_head;
    curve: mean inner pooled and within AUROC of every grid value."""
    from scipy import sparse
    if not sparse.issparse(Xtr):
        Xtr, Xte = np.asarray(Xtr), np.asarray(Xte)
    ytr, ptr = np.asarray(ytr), np.asarray(ptr)
    if transform is None:
        transform = standardise if scale else (lambda a, b: (a, b))
    folds = grouped_folds(ptr)
    W = np.full((len(folds), len(grid)), np.nan)
    P = np.full((len(folds), len(grid)), np.nan)
    held = []
    for k, (a, b) in enumerate(folds):
        Za, Zb = transform(Xtr[a], Xtr[b])
        sc = path(Za, ytr[a], ptr[a], Zb, grid, seed)
        held.append(sc)
        for g, s in enumerate(sc):
            P[k, g], W[k, g] = score_pair(c, s, ytr[b], ptr[b])
    mw, mp = np.nanmean(W, axis=0), np.nanmean(P, axis=0)
    chosen = {"within": int(np.nanargmax(mw)), "pooled": int(np.nanargmax(mp))}
    Ztr, Zte = transform(Xtr, Xte)
    out = {"curve": {"grid": [float(v) for v in grid], "inner_within": mw.tolist(),
                     "inner_pooled": mp.tolist()}}
    fitted = {}
    for crit, g in chosen.items():
        if g not in fitted:
            fitted[g] = path(Ztr, ytr, ptr, Zte, grid[:g + 1], seed)[-1]
        oof = np.full(len(ytr), np.nan)
        for (a, b), sc in zip(folds, held):
            oof[b] = sc[g]
        out[crit] = {"scores": fitted[g], "value": float(grid[g]),
                     "edge": edge_of(g, grid, getattr(path, "strong_end", "first")), "oof": oof}
    return out


def two_head(pair, point, ytr, ptr, c, gammas=GAMMA_GRID):
    """s = z(pair score) + gamma * z(point score). pair and point come from tuned(); each head uses
    the setting chosen for the score it is there for (within and pooled). gamma is chosen on the
    held-out training scores, to maximise the mean of the within-question and pooled AUROC."""
    hW, hB = pair["within"], point["pooled"]
    folds = grouped_folds(ptr)
    stats = {}
    for name, h in (("W", hW), ("B", hB)):
        stats[name] = (float(np.nanmean(h["oof"])), float(np.nanstd(h["oof"])) + 1e-12)
    zW = (hW["oof"] - stats["W"][0]) / stats["W"][1]
    zB = (hB["oof"] - stats["B"][0]) / stats["B"][1]
    crit = np.full((len(folds), len(gammas)), np.nan)
    for k, (a, b) in enumerate(folds):
        for g, gam in enumerate(gammas):
            p, w = score_pair(c, zW[b] + gam * zB[b], ytr[b], ptr[b])
            crit[k, g] = 0.5 * (p + w)
    m = np.nanmean(crit, axis=0)
    g = int(np.nanargmax(m))
    te = (hW["scores"] - stats["W"][0]) / stats["W"][1] \
        + gammas[g] * (hB["scores"] - stats["B"][0]) / stats["B"][1]
    return {"scores": te, "value": float(gammas[g]),
            "edge": "" if 0 < g < len(gammas) - 1 else ("pair_only" if g == 0 else "point_dominated")}


# ---------------------------------------------------------------------------------------------
# pairs matched for length and likelihood
# ---------------------------------------------------------------------------------------------

def matched_pairs(y, pid, length, nll, cal_len, cal_nll):
    """(wrong, right) rows of the same question whose answer lengths differ by at most cal_len tokens
    and, when nll is given, whose mean NLL differs by at most cal_nll standard deviations of nll over
    the rows passed in. Pairs with a missing value are dropped."""
    w, r = within_pairs(y, pid)
    keep = np.abs(length[w] - length[r]) <= cal_len
    if nll is not None:
        sd = float(np.nanstd(nll)) + 1e-12
        d = np.abs(nll[w] - nll[r])
        keep &= np.where(np.isfinite(d), d <= cal_nll * sd, False)
    return w[keep], r[keep]


def pair_stats(scores, y, pid, pairs):
    """Per question with at least one listed pair: pairs where the wrong answer scores higher (ties
    half) and pairs compared. Same layout as 78.same_question_stats, first column only."""
    w, r = pairs
    d = np.asarray(scores)[w] - np.asarray(scores)[r]
    q, inv = np.unique(np.asarray(pid)[w], return_inverse=True)
    inv = inv.ravel()
    hi = np.bincount(inv, weights=(d > 0) + 0.5 * (d == 0), minlength=len(q))
    n = np.bincount(inv, minlength=len(q)).astype(np.float64)
    return {"questions": q, "higher": hi[:, None], "pairs": n[:, None]}


def matched_auroc(scores, y, pid, pairs, draws):
    """Share of matched pairs ranked correctly, with the bootstrap distribution over whole questions.
    draws: a 92.QuestionDraws built on the question ids of the test rows."""
    st = pair_stats(scores, y, pid, pairs)
    if not len(st["questions"]):
        return None, None
    point = float(st["higher"].sum() / st["pairs"].sum())
    C = draws.counts[:, draws.column(st["questions"])]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (C @ st["higher"][:, 0]) / (C @ st["pairs"][:, 0])
    return point, d


# ---------------------------------------------------------------------------------------------
# simulation (the three worlds quoted in the record)
# ---------------------------------------------------------------------------------------------

def sim_world(rng, F, QTR, QTE, K, alpha, beta, rho):
    Q = QTR + QTE
    pid = np.repeat(np.arange(Q), K)
    U, E = rng.standard_normal((Q, F)), rng.standard_normal((Q * K, F))
    X = np.sqrt(rho) * U[pid] + np.sqrt(1 - rho) * E
    n_sig = min(60, F // 3)
    wq, wa = np.zeros(F), np.zeros(F)
    wq[:n_sig] = rng.standard_normal(n_sig)
    wa[n_sig:2 * n_sig] = rng.standard_normal(n_sig)
    h, s = U @ (wq / np.linalg.norm(wq)), E @ (wa / np.linalg.norm(wa))
    logit = alpha * h[pid] + beta * s
    y = (rng.uniform(size=Q * K) < 1 / (1 + np.exp(-(logit - np.median(logit))))).astype(int)
    tr, te = pid < QTR, pid >= QTR
    return X[tr], y[tr], pid[tr], X[te], y[te], pid[te]


def simulate(F=896, QTR=500, QTE=170, K=10, reps=4, grid=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), worlds=None,
             log=print):
    """Synthetic. Says how reliable a fixed C = 1 comparison of ordinary and pair training is at our
    size, not what happens on real hidden states."""
    c = canonical()
    worlds = worlds or ((1.2, 1.5, 0.6), (1.2, 1.5, 0.9), (0.4, 2.5, 0.6))
    out = []
    for alpha, beta, rho in worlds:
        P, W, D = np.zeros((reps, len(grid))), np.zeros((reps, len(grid))), []
        for rep in range(reps):
            Xtr, ytr, ptr, Xte, yte, pte = sim_world(np.random.default_rng(rep), F, QTR, QTE, K,
                                                     alpha, beta, rho)
            _, d, _ = question_stats(Xtr, ytr, ptr)
            D.append(score_pair(c, Xte @ d, yte, pte)[1])
            for g, s in enumerate(point_path(Xtr, ytr, ptr, Xte, grid, 0)):
                P[rep, g] = score_pair(c, s, yte, pte)[1]
            for g, s in enumerate(pair_path(Xtr, ytr, ptr, Xte, grid, 0)):
                W[rep, g] = score_pair(c, s, yte, pte)[1]
        mp, mw, md = P.mean(0), W.mean(0), float(np.mean(D))
        g1 = grid.index(1.0)
        res = {"alpha": alpha, "beta": beta, "rho": rho, "grid": list(grid),
               "point_within": mp.tolist(), "pair_within": mw.tolist(), "direction_within": md,
               "best_pair_C": float(grid[int(np.argmax(mw))]),
               "best_pair_minus_ends": float(mw.max() - max(mw[g1], md)),
               "pair_minus_point_at_1": float(mw[g1] - mp[g1]),
               "pair_minus_point_best": float(mw.max() - mp.max())}
        out.append(res)
        log("  world alpha %.1f beta %.1f rho %.1f | best C for pairs %g, beats the better of (C=1, direction) "
            "by %+.4f | pairs minus ordinary: C=1 %+.4f, each at its best %+.4f"
            % (alpha, beta, rho, res["best_pair_C"], res["best_pair_minus_ends"],
               res["pair_minus_point_at_1"], res["pair_minus_point_best"]))
    return out


# ---------------------------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------------------------

def self_test():
    c = canonical()
    rng = np.random.default_rng(0)

    # 1. the random-sign pair design has exactly the loss of the mirrored design used in 91
    from sklearn.linear_model import LogisticRegression
    Q, K, F = 60, 10, 12
    pid = np.repeat(np.arange(Q) * 3, K)
    y = (rng.uniform(size=Q * K) < 0.4).astype(int)
    X = rng.standard_normal((Q * K, F))
    X[:, 0] += 0.8 * y
    Z, _ = standardise(X, X)
    Xd, lab, wt = pair_design(Z, y, pid, 0)
    flipped = LogisticRegression(fit_intercept=False, C=0.1, max_iter=5000, tol=1e-10).fit(
        Xd, lab, sample_weight=wt).coef_.ravel()
    w, r = within_pairs(y, pid)
    D = Z[w] - Z[r]
    mirrored = LogisticRegression(fit_intercept=False, C=0.05, max_iter=5000, tol=1e-10).fit(
        np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))],
        sample_weight=np.r_[wt, wt]).coef_.ravel()
    assert np.allclose(flipped, mirrored, atol=1e-4), np.abs(flipped - mirrored).max()
    print("  [PASS] the random-sign pair loss equals 91's mirrored pair loss (C halves, pairs count once)")

    # 1b. GPT's numerical check: after scaling, an isotropic ridge fit does not change when the features are rotated.
    #     If it did, the ridge would be reading the coordinate system, and the Tucker-2 comparison would be meaningless.
    Qrot = np.linalg.qr(rng.standard_normal((F, F)))[0]
    for C in (1e-4, 1e-1, 10.0):
        plain = point_path(Z, y, pid, Z, (C,), 0)[0]
        turned = point_path(Z @ Qrot, y, pid, Z @ Qrot, (C,), 0)[0]
        assert np.corrcoef(plain, turned)[0, 1] > 0.9999, (C, np.corrcoef(plain, turned)[0, 1])
    print("  [PASS] the ridge fit on standardised features is unchanged under a rotation of the features")

    # 2. Fisher: lambda to infinity gives the unfitted direction; a known covariance is used
    Zf, y2, p2 = Z, y, pid
    R, delta, _ = question_stats(Zf, y2, p2)
    far = fisher_question(Zf, y2, p2, Zf, (1e6,), 0)[0]
    assert abs(np.corrcoef(far, Zf @ delta)[0, 1]) > 0.999
    big = np.zeros((Q * K, F))
    big[:, 0] = 5.0 * rng.standard_normal(Q)[pid // 3]     # a large nuisance shared by a question's answers
    big[:, 1] = rng.standard_normal(Q * K)
    yy = (big[:, 1] + 0.5 * rng.standard_normal(Q * K) > 0).astype(int)
    Zb = standardise(big + 0.1 * rng.standard_normal(big.shape), big)[0]
    s_f = fisher_question(Zb, yy, pid, Zb, (1e-3,), 0)[0]
    assert score_pair(c, s_f, yy, pid)[1] > 0.75
    print("  [PASS] Fisher recovers the answer direction and reduces to the plain difference at large lambda")

    # 3. tuning: an answer direction hidden under noise is found at a stronger setting than C = 1, and
    #    a choice at the end of the grid is reported as such
    Xa, ya, pa, Xb, yb, pb = sim_world(np.random.default_rng(1), 300, 250, 120, 10, 1.2, 1.5, 0.6)
    t = tuned(pair_path, C_GRID, Xa, ya, pa, Xb, c, scale=False)
    v_tuned = score_pair(c, t["within"]["scores"], yb, pb)[1]
    v_fixed = score_pair(c, pair_path(Xa, ya, pa, Xb, (1.0,), 0)[0], yb, pb)[1]
    print("    (pair training, 2,500 answers x 300 features: tuned %.3f at C=%g%s, fixed C=1 %.3f)"
          % (v_tuned, t["within"]["value"], " (EDGE)" if t["within"]["edge"] else "", v_fixed))
    assert v_tuned > v_fixed - 0.01
    assert np.isfinite(t["within"]["oof"]).all() and len(t["within"]["oof"]) == len(ya)
    narrow = tuned(pair_path, (1e-6, 1e-5), Xa, ya, pa, Xb, c, scale=False)["within"]
    assert narrow["edge"] in ("limit_end", "weak_end"), narrow["edge"]
    assert edge_of(0, C_GRID) == "limit_end" and edge_of(3, C_GRID) == "" and edge_of(len(C_GRID) - 1, C_GRID) == "weak_end"
    assert edge_of(0, LAMBDA_GRID, "last") == "weak_end" and edge_of(len(LAMBDA_GRID) - 1, LAMBDA_GRID, "last") == "limit_end"
    print("  [PASS] tuning beats or matches C=1 in the simulated regime, and reports a choice at a grid end")

    # 3b. the same at our smallest real training size: 226 questions x 10 answers and 896 features (Qwen TyDiQA-GP).
    #     Wave 1's self-test used 20 features and 200 questions, where regularisation barely matters, and it passed.
    Xs, ys, ps, Xh, yh, ph = sim_world(np.random.default_rng(2), 896, 226, 170, 10, 1.2, 1.5, 0.6)
    for name, path, grid in (("ordinary", point_path, C_GRID), ("pairs", pair_path, C_GRID),
                             ("fisher", fisher_question, LAMBDA_GRID)):
        r = tuned(path, grid, Xs, ys, ps, Xh, c, scale=False)["within"]
        base = path(Xs, ys, ps, Xh, (1.0,), 0)[0]
        got, ref = score_pair(c, r["scores"], yh, ph)[1], score_pair(c, base, yh, ph)[1]
        print("    (real size, %-8s tuned %.3f at %g%s; untuned setting 1: %.3f)"
              % (name, got, r["value"], " " + r["edge"] if r["edge"] else "", ref))
        assert got > ref - 0.02 and got > 0.5, (name, got, ref)
    print("  [PASS] every reader tunes without harm at 226 training questions and 896 features")

    # 4. the inner held-out scores really are held out: a feature that only memorises the training rows
    #    looks perfect in-sample and at chance out of sample
    noise = rng.standard_normal((1000, 400))
    yn = (rng.uniform(size=1000) < 0.5).astype(int)
    pn = np.repeat(np.arange(100), 10)
    t0 = tuned(point_path, (1.0, 10.0), noise, yn, pn, noise[:50], c)
    in_sample = score_pair(c, point_path(noise, yn, pn, noise, (10.0,), 0)[0], yn, pn)[0]
    oof_auc = score_pair(c, t0["pooled"]["oof"], yn, pn)[0]
    assert in_sample > 0.8 and abs(oof_auc - 0.5) < 0.06, (in_sample, oof_auc)
    print("  [PASS] held-out training scores are out of fold (in-sample %.2f, held-out %.2f on noise)"
          % (in_sample, oof_auc))

    # 5. two heads: pure pair at gamma 0, point-dominated at large gamma, and the choice is recorded
    pair = tuned(pair_path, C_GRID, Xa, ya, pa, Xb, c, scale=False)
    point = tuned(point_path, C_GRID, Xa, ya, pa, Xb, c, scale=False)
    th = two_head(pair, point, ya, pa, c)
    assert len(th["scores"]) == len(yb) and th["value"] in GAMMA_GRID
    only_pair = two_head(pair, point, ya, pa, c, gammas=(0.0,))["scores"]
    assert np.allclose(np.argsort(only_pair), np.argsort(pair["within"]["scores"]))
    p_th, w_th = score_pair(c, th["scores"], yb, pb)
    print("  [PASS] two heads: gamma %.2g, held-out pooled %.3f, within %.3f (pair alone pooled %.3f)"
          % (th["value"], p_th, w_th, score_pair(c, pair["within"]["scores"], yb, pb)[0]))

    # 6. matched pairs: same question, within the calipers, and a length-only reader scores 0.5 on them
    Q, K = 300, 10
    pm = np.repeat(np.arange(Q), K)
    length = rng.integers(4, 40, size=Q * K).astype(float)
    ym = (rng.uniform(size=Q * K) < 1 / (1 + np.exp(-(length - 20) / 4))).astype(int)   # longer = wrong
    nll = rng.standard_normal(Q * K)
    w2, r2 = matched_pairs(ym, pm, length, None, 1, 0.1)
    assert (pm[w2] == pm[r2]).all() and (ym[w2] == 1).all() and (ym[r2] == 0).all()
    assert (np.abs(length[w2] - length[r2]) <= 1).all()
    w3, r3 = matched_pairs(ym, pm, length, nll, 1, 0.1)
    assert len(w3) < len(w2) and (np.abs(nll[w3] - nll[r3]) <= 0.1 * np.nanstd(nll) + 1e-9).all()
    s92 = _load("s92", "92_text_and_forest.py")
    draws = s92.QuestionDraws(pm, 200, 0)
    raw_all = score_pair(c, length, ym, pm)[1]
    pt, d = matched_auroc(length, ym, pm, (w2, r2), draws)
    assert raw_all > 0.75 and abs(pt - 0.5) < 0.08 and np.nanstd(d) > 0, (raw_all, pt)
    print("  [PASS] length-matched pairs: %d pairs, a length reader drops from %.2f to %.2f"
          % (len(w2), raw_all, pt))
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.simulate:
        t0 = time.time()
        simulate()
        print("  (%.0fs)" % (time.time() - t0))
        return
    p.print_help()


if __name__ == "__main__":
    main()
