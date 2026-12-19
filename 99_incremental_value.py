"""
99_incremental_value.py -- W2-E2: what do hidden states add over a strong text baseline? (B+H) - B.

Design: docs/wave2/W2-E2_design.md, version 3. Section numbers below refer to it.

Modes (each CPU; one job per cell):
  --null        section 7.0 null pilot: B, and the B+H stack with H permuted within each question
                (20 draws per seed). The real H never enters a fit. Writes null_<model>_<ds>.json/.npz.
  --fix-margin  (parked) fixes a margin m from null pilots; not part of the current flow.
  (default)     the full run: every reader of section 5, the contrasts of section 6 with their CIs, and
                the permutation control (drawn here, or reused from a matching null pilot). No margin and
                no outcome labels: those are interpreted after the numbers are in.
  --summarize   every finished cell's contrasts in one table (summary.json).
  --part S      the full run for seed S only, saved to parts/<model>_<ds>_seed<S>.pkl (one job per seed).
  --merge       aggregates the 5 parts into the cell's iv json; identical to a one-job run.
  --n-perm K    permutation-control draws per seed (default 20).
  --self-test   synthetic data only.

Scores are hallucination scores: higher = more likely wrong (label 1). Within-question AUROC counts
(wrong, right) pairs of the same question in which the wrong answer scores higher, ties 0.5.

  python 99_incremental_value.py --self-test
  python 99_incremental_value.py --null --model_folder llama-3.1-8b --dataset tydiqa_gp
  python 99_incremental_value.py --fix-margin
  python 99_incremental_value.py --model_folder llama-3.1-8b --dataset tydiqa_gp
  python 99_incremental_value.py --summarize
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

OUT_DIR = os.path.join(HERE, "results", "incremental_value")
CONDITION = "triple_concat"
N_INNER = 3
B_GRID = [float(10.0 ** e) for e in range(-4, 5)]          # 1e-4 .. 1e4
H_GRID = [float(10.0 ** e) for e in range(-6, 4)]          # 1e-6 .. 1e3
CH_GRID = [0.0] + H_GRID                                    # 0 = passthrough (no H)
HSEL_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
HGB_GRID = [(0.05, 15), (0.05, 31), (0.1, 15), (0.1, 31)]   # (learning rate, max leaf nodes)
HGB_ITER = 200
N_BOOT = 5000
N_PERM = 20
M_DEFAULT, M_WIDE, HALF_WIDTH_MAX = 2.0, 3.0, 1.5
MIN_GATE_MIXED = 240
LR_MAX_ITER = 3000
DATASETS = ("truthfulqa", "nq_open", "tydiqa_gp")
MODELS = ("qwen-2.5-7b-instruct", "llama-3.1-8b")
REGIME = {"truthfulqa": "closed-book", "nq_open": "closed-book", "tydiqa_gp": "passage"}
PROV_DIR = {"truthfulqa": "provenance_v3", "tydiqa_gp": "provenance_v3", "nq_open": "provenance_v3_nq"}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def mods():
    if not _mods:
        s61 = _load("s61", "61_flatten_control.py")
        _mods.update({"s61": s61, "s44": s61.mods()["s44"], "s97": _load("s97", "97_provenance_check.py"),
                      "s98": _load("s98", "98_text_evidence.py"), "s94": _load("s94", "94_answer_nll.py"),
                      "s92": _load("s92", "92_text_and_forest.py")})
    return _mods


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


SCRIPT_SHA256 = sha256_file(os.path.abspath(__file__))


def canonical():
    import methods.base as B
    return B.canonical()


def grouped_folds(pid, n=N_INNER):
    from sklearn.model_selection import GroupKFold
    return [(a, b) for a, b in GroupKFold(n_splits=n).split(np.zeros(len(pid)), groups=pid)]


# ---------------------------------------------------------------------------------------------
# section 8 hard gate 3: the leakage ledger
# ---------------------------------------------------------------------------------------------

class Ledger:
    """Every fit records the questions it was fitted on and the questions it scores; they must not overlap."""

    def __init__(self):
        self.n = 0

    def record(self, what, fit_pid, scored_pid):
        a, b = np.unique(fit_pid), np.unique(scored_pid)
        both = np.intersect1d(a, b)
        if len(both):
            raise AssertionError("LEAKAGE in %s: %d scored questions were in the fit (e.g. %s)"
                                 % (what, len(both), both[:5].tolist()))
        self.n += 1


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------

def question_stats(s, y, pid, conf=None):
    """Per mixed question: pairs with the wrong answer higher (ties half) and pairs compared. conf =
    (nll_mean, sib_rouge): keep only the confident-error pairs of section 6 (wrong answer's mean NLL no
    higher AND its sibling ROUGE-L no lower; non-finite pairs dropped)."""
    s, y, pid = np.asarray(s, dtype=np.float64), np.asarray(y), np.asarray(pid)
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    ids, hi, pr = [], [], []
    for g in groups:
        w, r = g[y[g] == 1], g[y[g] == 0]
        if len(w) == 0 or len(r) == 0:
            continue
        d = s[w][:, None] - s[r][None, :]
        M = np.isfinite(d)
        if conf is not None:
            nll, sib = conf
            M &= (nll[w][:, None] <= nll[r][None, :]) & (sib[w][:, None] >= sib[r][None, :])
            M &= np.isfinite(nll[w])[:, None] & np.isfinite(nll[r])[None, :]
            M &= np.isfinite(sib[w])[:, None] & np.isfinite(sib[r])[None, :]
        ids.append(pid[g[0]])
        hi.append(((d > 0) & M).sum() + 0.5 * ((d == 0) & M).sum())
        pr.append(M.sum())
    return np.asarray(ids), np.asarray(hi, dtype=np.float64), np.asarray(pr, dtype=np.float64)


def within_auroc(s, y, pid):
    _, hi, pr = question_stats(s, y, pid)
    return float(hi.sum() / pr.sum()) if pr.sum() > 0 else float("nan")


def top1_stats(s, y, pid):
    """Per mixed question: credit for the lowest-scored answer being right; k tied lowest answers share it."""
    s, y, pid = np.asarray(s, dtype=np.float64), np.asarray(y), np.asarray(pid)
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    ids, credit, ties = [], [], 0
    for g in groups:
        if y[g].min() == y[g].max():
            continue
        low = g[s[g] == s[g].min()]
        ids.append(pid[g[0]])
        credit.append(float((y[low] == 0).mean()))
        ties += int(len(low) > 1)
    return np.asarray(ids), np.asarray(credit), ties


def pooled_auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < np.mean(y) < 1 else float("nan")


class Draws:
    """Question cluster bootstrap shared by every seed and reader (section 6): draw b weights question k by
    counts[b, k]. Built from 92.QuestionDraws so the multinomial draw is the one Wave 1 used."""

    def __init__(self, pid_all, n_boot, seed=0):
        self.q = mods()["s92"].QuestionDraws(pid_all, n_boot, seed) if n_boot else None
        self.counts = self.q.counts if self.q else None

    def cols(self, ids):
        return self.q.column(ids)

    def ratio(self, ids, num, den):
        C = self.counts[:, self.cols(ids)]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (C @ num) / (C @ den)


def seed_metrics(draws, s, y, pid, conf):
    """Point values and bootstrap draws of one reader on one seed's test rows."""
    ids, hi, pr = question_stats(s, y, pid)
    cids, chi, cpr = question_stats(s, y, pid, conf)
    tids, cred, ties = top1_stats(s, y, pid)
    point = {"within": float(hi.sum() / pr.sum()) if pr.sum() else float("nan"),
             "pooled": pooled_auroc(s, y),
             "top1": float(cred.mean()) if len(cred) else float("nan"),
             "conf": float(chi.sum() / cpr.sum()) if cpr.sum() else float("nan"),
             "n_mixed": int(len(ids)), "n_pairs": int(pr.sum()), "n_conf_pairs": int(cpr.sum()),
             "n_conf_questions": int((cpr > 0).sum()), "top1_ties": int(ties)}
    boot = {"within": draws.ratio(ids, hi, pr), "top1": draws.ratio(tids, cred, np.ones_like(cred)),
            "conf": draws.ratio(cids, chi, cpr)}
    return point, boot


def contrast(points, boots, a, b, metric="within"):
    """a minus b, in AUROC points (x100). points/boots: one dict per seed keyed by reader."""
    pa = [p[a][metric] for p in points]
    pb = [p[b][metric] for p in points]
    with np.errstate(invalid="ignore"):
        da = np.nanmean(np.stack([bt[a][metric] for bt in boots]), axis=0)
        db = np.nanmean(np.stack([bt[b][metric] for bt in boots]), axis=0)
    d = 100.0 * (da - db)
    d = d[np.isfinite(d)]
    delta = 100.0 * float(np.nanmean(np.asarray(pa) - np.asarray(pb)))
    if len(d) < 10:
        return {"delta": delta, "n_draws": int(len(d))}
    p = np.percentile(d, [2.5, 5, 95, 97.5])
    se = float(np.std(d, ddof=1))
    return {"delta": delta, "lb975": float(p[0]), "ci90": [float(p[1]), float(p[2])],
            "ci95": [float(p[0]), float(p[3])], "half90": float((p[2] - p[1]) / 2), "se": se,
            "mde80": float(2.80 * se), "n_draws": int(len(d))}


# ---------------------------------------------------------------------------------------------
# section 7: decisions (pure)
# ---------------------------------------------------------------------------------------------

def cell_outcome(c, m):
    if "lb975" not in c:
        return "inconclusive"
    if c["delta"] >= m and c["lb975"] > 0:
        return "adds"
    if -m < c["ci90"][0] and c["ci90"][1] < m:
        return "adds nothing"
    return "inconclusive"


def dataset_outcome(a, b):
    if a == b and a in ("adds", "adds nothing"):
        return "H adds" if a == "adds" else "H adds nothing"
    if {a, b} == {"adds", "adds nothing"}:
        return "model-dependent"
    return "inconclusive"


def decided(ds_out):
    return ds_out in ("H adds", "H adds nothing", "model-dependent")


def closed_book(tqa, nq):
    if decided(tqa) and decided(nq):
        return tqa if tqa == nq else "dataset-dependent"
    return "undecided"


def contradiction(lr_outcome, nl, m):
    """Section 7.4: LR says nothing while the nonlinear contrast meets 'adds', or LR adds while nonlinear <= 0."""
    if "lb975" not in nl:
        return False
    nl_adds = nl["delta"] >= m and nl["lb975"] > 0
    return (lr_outcome == "adds nothing" and nl_adds) or (lr_outcome == "adds" and nl["delta"] <= 0)


def storyline_gate(cells, gate_cells):
    """cells: {(model, ds): {"outcome", "contradiction"}}. Returns the section 7.4 verdict with its reasons."""
    gc = [k for k in gate_cells if k in cells]
    n_dec = sum(cells[k]["outcome"] in ("adds", "adds nothing") for k in gc)
    ds_out = {}
    for ds in DATASETS:
        ks = [(mo, ds) for mo in MODELS if (mo, ds) in gc]
        if len(ks) == 2:
            ds_out[ds] = dataset_outcome(cells[ks[0]]["outcome"], cells[ks[1]]["outcome"])
    n_ds = sum(decided(v) for v in ds_out.values())
    need_ds = min(2, len(ds_out))
    contra = [list(k) for k in gc if cells[k].get("contradiction")]
    ok = (3 * n_dec >= 2 * len(gc)) and n_ds >= need_ds and not contra and len(gc) > 0
    reg = {"closed-book": closed_book(ds_out.get("truthfulqa", "inconclusive"), ds_out.get("nq_open", "inconclusive")),
           "passage": ds_out.get("tydiqa_gp", "inconclusive")}
    return {"gate": "STRONG" if ok else "WEAK", "decisive_cells": n_dec, "gate_cells": len(gc),
            "datasets": ds_out, "datasets_decided": n_ds, "datasets_needed": need_ds,
            "contradictions": contra, "regimes": reg}


def margin_rule(half_widths):
    """Section 7.0: m = 2.0 if the null half-width is <= 1.5 in at least two-thirds of the gate cells, else 3.0."""
    hw = [h for h in half_widths if np.isfinite(h)]
    n_ok = sum(h <= HALF_WIDTH_MAX for h in hw)
    m = M_DEFAULT if hw and 3 * n_ok >= 2 * len(half_widths) else M_WIDE
    return {"m": m, "n_cells": len(half_widths), "n_within_1_5": n_ok}


# ---------------------------------------------------------------------------------------------
# section 4: B's design matrix (fold-local transforms, block balance)
# ---------------------------------------------------------------------------------------------

class TextInputs:
    """texts; meaning (dense: a, q*a, |q-a|); evidence (dense scalars incl. likelihood), with names."""

    def __init__(self, texts, meaning, evidence, names):
        self.texts = np.asarray(texts, dtype=object)
        self.meaning = np.asarray(meaning, dtype=np.float32)
        self.evidence = np.asarray(evidence, dtype=np.float64)
        self.names = list(names)

    def design(self, fit, others, drop=()):
        """Sparse design for the fit rows and each array of other rows. Everything fitted on `fit` only:
        TF-IDF vocabulary, imputation medians, scalers. Dense blocks standardised, then divided by
        sqrt(width) so each block's mean squared row norm on the fit rows is 1 (TF-IDF rows have norm 1)."""
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfVectorizer
        keep = [j for j, nm in enumerate(self.names) if nm not in drop]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        try:
            Wf = vec.fit_transform(self.texts[fit])
            Wo = [vec.transform(self.texts[o]) for o in others]
        except ValueError:            # empty vocabulary (tiny synthetic folds): no words block
            Wf, Wo = sparse.csr_matrix((len(fit), 0)), [sparse.csr_matrix((len(o), 0)) for o in others]

        def dense(M, cols=None):
            Mf = M[fit] if cols is None else M[fit][:, cols]
            Mf = np.where(np.isfinite(Mf), Mf, np.nan)
            med = np.nanmedian(Mf, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Mf = np.where(np.isfinite(Mf), Mf, med)
            mu, sd = Mf.mean(0), Mf.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            k = np.sqrt(max(Mf.shape[1], 1))
            out = [(Mf - mu) / sd / k]
            for o in others:
                Mo = M[o] if cols is None else M[o][:, cols]
                Mo = np.where(np.isfinite(Mo), Mo, med)
                out.append((Mo - mu) / sd / k)
            return out

        mean_b = dense(self.meaning)
        ev_b = dense(self.evidence, keep)
        Xf = sparse.hstack([Wf, sparse.csr_matrix(mean_b[0]), sparse.csr_matrix(ev_b[0])]).tocsr()
        Xo = [sparse.hstack([Wo[i], sparse.csr_matrix(mean_b[i + 1]), sparse.csr_matrix(ev_b[i + 1])]).tocsr()
              for i in range(len(others))]
        return Xf, Xo


def lr_path(Xf, yf, Xo, grid, seed):
    """Balanced-weight logistic regression at each C in grid (ascending, warm start). Returns, per C, the
    decision values on each array of Xo."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(class_weight="balanced", max_iter=LR_MAX_ITER, warm_start=True,
                             random_state=seed, C=grid[0])
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for C in grid:
            clf.set_params(C=C)
            clf.fit(Xf, yf)
            out.append([clf.decision_function(X) for X in Xo])
    return out


def edge(i, grid):
    return "" if 0 < i < len(grid) - 1 else ("low_end" if i == 0 else "high_end")


# ---------------------------------------------------------------------------------------------
# section 5.1: B, fully cross-fitted
# ---------------------------------------------------------------------------------------------

def crossfit_b(T, y, pid, tr, te, folds, seed, ledger, drop=(), refit=False):
    """Returns s_B over all rows (OOF on tr, average of the 3 fold models on te), the level-2 cache used by
    the stack tuning (OOF on each R_k and the averaged score on fold k, both at C_k), and the chosen Cs."""
    n = len(y)
    sB = np.full(n, np.nan)
    tests, level2, info = [], [], {"C_k": [], "edge": []}
    fk_paths = []
    for k, (a, b) in enumerate(folds):
        Rk, fk = tr[a], tr[b]
        sub = grouped_folds(pid[Rk])
        W = np.full((len(sub), len(B_GRID)), np.nan)
        val_s, fk_s = [], []
        for j, (sa, sb) in enumerate(sub):
            fit, val = Rk[sa], Rk[sb]
            Xf, (Xv, Xk) = T.design(fit, [val, fk], drop)
            ledger.record("B level-2 fit k=%d j=%d" % (k, j), pid[fit], np.concatenate([pid[val], pid[fk]]))
            path = lr_path(Xf, y[fit], [Xv, Xk], B_GRID, seed)
            for g, (sv, sk) in enumerate(path):
                W[j, g] = within_auroc(sv, y[val], pid[val])
            val_s.append([p[0] for p in path])
            fk_s.append([p[1] for p in path])
        g = int(np.nanargmax(np.nanmean(W, axis=0)))
        info["C_k"].append(B_GRID[g])
        info["edge"].append(edge(g, B_GRID))
        oof_R = np.full(n, np.nan)
        for j, (sa, sb) in enumerate(sub):
            oof_R[Rk[sb]] = val_s[j][g]
        level2.append({"oof_R": oof_R, "fk": np.mean([fk_s[j][g] for j in range(len(sub))], axis=0)})
        Xf, (Xk, Xt) = T.design(Rk, [fk, te], drop)
        ledger.record("B fold model k=%d" % k, pid[Rk], np.concatenate([pid[fk], pid[te]]))
        path = lr_path(Xf, y[Rk], [Xk, Xt], B_GRID, seed)
        sB[fk] = path[g][0]
        tests.append(path[g][1])
        fk_paths.append([within_auroc(p[0], y[fk], pid[fk]) for p in path])
    sB[te] = np.mean(tests, axis=0)
    out = {"sB": sB, "level2": level2, "info": info}
    if refit:            # sensitivity only: one B refit on all of tr, C chosen by the 3 folds' fold-k AUROC
        g = int(np.nanargmax(np.nanmean(fk_paths, axis=0)))
        Xf, (Xt,) = T.design(tr, [te], drop)
        ledger.record("B refit", pid[tr], pid[te])
        s = np.full(n, np.nan)
        s[te] = lr_path(Xf, y[tr], [Xt], [B_GRID[g]], seed)[0][0]
        out["refit"] = s
        out["info"]["C_refit"] = B_GRID[g]
    return out


# ---------------------------------------------------------------------------------------------
# section 5.3: the nested stack (unpenalised intercept, w_B >= 0, L2 on w_H only)
# ---------------------------------------------------------------------------------------------

def balanced_weights(y):
    y = np.asarray(y)
    n, n1 = len(y), int(y.sum())
    return np.where(y == 1, n / (2.0 * max(n1, 1)), n / (2.0 * max(n - n1, 1)))


def stack_objective(theta, zB, H, t, w, C_H):
    """theta = (b, w_B, w_H...). Weighted logistic loss + ||w_H||^2 / (2 C_H); t in {-1, +1}."""
    b, wb, wh = theta[0], theta[1], theta[2:]
    f = b + wb * zB + H @ wh
    m = -t * f
    loss = np.logaddexp(0.0, m)
    sig = 0.5 * (1.0 + np.tanh(0.5 * m))           # d/dm log(1+e^m), stable
    g_f = -t * sig * w
    val = float((w * loss).sum() + (wh @ wh) / (2.0 * C_H))
    grad = np.concatenate([[g_f.sum(), g_f @ zB], H.T @ g_f + wh / C_H])
    return val, grad


def stack_fit(zB, H, y, C_H, init=None):
    from scipy.optimize import minimize
    t = np.where(np.asarray(y) == 1, 1.0, -1.0)
    w = balanced_weights(y)
    x0 = np.zeros(2 + H.shape[1]) if init is None else init
    bounds = [(None, None), (0.0, None)] + [(None, None)] * H.shape[1]
    r = minimize(stack_objective, x0, args=(zB, H, t, w, C_H), jac=True, method="L-BFGS-B",
                 bounds=bounds, options={"maxiter": 2000})
    return r.x


def stack_score(theta, zB, H):
    return theta[0] + theta[1] * zB + H @ theta[2:]


def zfit(s):
    mu, sd = float(np.mean(s)), float(np.std(s))
    return mu, (sd if sd > 0 else 1.0)


def hstd(Z, fit):
    mu, sd = Z[fit].mean(0), Z[fit].std(0)
    return (Z - mu) / np.where(sd > 0, sd, 1.0)


def stack_path(zf, Hf, yf, zo, Ho):
    """Scores on the other rows at every C_H of CH_GRID; C_H = 0 returns the B score itself."""
    out, init = [], None
    for C in CH_GRID:
        if C == 0.0:
            out.append(None)
            continue
        init = stack_fit(zf, Hf, yf, C, init)
        out.append((stack_score(init, zo, Ho), init))
    return out


def run_stack(Zs, cb, y, pid, tr, te, folds, ledger, perm=None):
    """Zs: {"tr": Z from PCA on tr, k: Z from PCA on R_k}; cb: crossfit_b output. perm: row permutation
    applied to every Z (the within-question control; the bases do not depend on it). Returns test scores
    over all rows (NaN outside te), the chosen C_H and the inner curve."""
    P = (lambda Z: Z) if perm is None else (lambda Z: Z[perm])
    W = np.full((len(folds), len(CH_GRID)), np.nan)
    for k, (a, b) in enumerate(folds):
        Rk, fk = tr[a], tr[b]
        lv = cb["level2"][k]
        mu, sd = zfit(lv["oof_R"][Rk])
        H = hstd(P(Zs[k]), Rk)
        ledger.record("stack tune k=%d" % k, pid[Rk], pid[fk])
        path = stack_path((lv["oof_R"][Rk] - mu) / sd, H[Rk], y[Rk], (lv["fk"] - mu) / sd, H[fk])
        for g, r in enumerate(path):
            W[k, g] = within_auroc(lv["fk"] if r is None else r[0], y[fk], pid[fk])
    mean = np.nanmean(W, axis=0)
    g = int(np.flatnonzero(mean >= np.nanmax(mean) - 1e-12)[0])      # ties go to the smaller C_H
    C = CH_GRID[g]
    s = np.full(len(y), np.nan)
    theta = None
    if C == 0.0:
        s[te] = cb["sB"][te]                                           # passthrough, verbatim
    else:
        mu, sd = zfit(cb["sB"][tr])
        H = hstd(P(Zs["tr"]), tr)
        ledger.record("stack final", pid[tr], pid[te])
        theta = stack_fit((cb["sB"][tr] - mu) / sd, H[tr], y[tr], C)
        s[te] = stack_score(theta, (cb["sB"][te] - mu) / sd, H[te])
    return {"s": s, "C_H": C, "edge": edge(g, CH_GRID) if g > 0 else "passthrough", "curve": mean.tolist(),
            "w_B": None if theta is None else float(theta[1])}


def passthrough_check(cb, te):
    """Hard gate 2: at C_H = 0 the stack returns s_B verbatim, so its ranking equals B's."""
    s = np.full(len(cb["sB"]), np.nan)
    s[te] = cb["sB"][te]
    return bool(np.array_equal(s[te], cb["sB"][te]))


# ---------------------------------------------------------------------------------------------
# sections 5.2, 5.4: H alone, the nonlinear pair, H_sel
# ---------------------------------------------------------------------------------------------

def run_h_alone(Zs, y, pid, tr, te, folds, seed, ledger, grid=H_GRID):
    W = np.full((len(folds), len(grid)), np.nan)
    for k, (a, b) in enumerate(folds):
        Rk, fk = tr[a], tr[b]
        H = hstd(Zs[k], Rk)
        ledger.record("H alone tune k=%d" % k, pid[Rk], pid[fk])
        for g, (sk,) in enumerate(lr_path(H[Rk], y[Rk], [H[fk]], grid, seed)):
            W[k, g] = within_auroc(sk, y[fk], pid[fk])
    mean = np.nanmean(W, axis=0)
    g = int(np.nanargmax(mean))
    H = hstd(Zs["tr"], tr)
    ledger.record("H alone final", pid[tr], pid[te])
    s = np.full(len(y), np.nan)
    s[te] = lr_path(H[tr], y[tr], [H[te]], [grid[g]], seed)[0][0]
    return {"s": s, "C": grid[g], "edge": edge(g, grid), "inner_best": float(mean[g])}


def hgb(X, y, Xo, lr, leaves, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=HGB_ITER,
                                         early_stopping=False, class_weight="balanced", random_state=seed)
    clf.fit(X, y)
    return clf.decision_function(Xo)


def run_nonlinear(Zs, cb, y, pid, tr, te, folds, seed, ledger):
    """Boosted B ([z(s_B)]) and boosted B+H ([z(s_B), H]); same grid, same fold-complement tuning."""
    out = {}
    for name, with_h in (("boost_B", False), ("boost_BH", True)):
        W = np.full((len(folds), len(HGB_GRID)), np.nan)
        for k, (a, b) in enumerate(folds):
            Rk, fk = tr[a], tr[b]
            lv = cb["level2"][k]
            mu, sd = zfit(lv["oof_R"][Rk])
            Xf = ((lv["oof_R"][Rk] - mu) / sd)[:, None]
            Xo = ((lv["fk"] - mu) / sd)[:, None]
            if with_h:
                H = hstd(Zs[k], Rk)
                Xf, Xo = np.hstack([Xf, H[Rk]]), np.hstack([Xo, H[fk]])
            ledger.record("%s tune k=%d" % (name, k), pid[Rk], pid[fk])
            for g, (lr, lv_) in enumerate(HGB_GRID):
                W[k, g] = within_auroc(hgb(Xf, y[Rk], Xo, lr, lv_, seed), y[fk], pid[fk])
        g = int(np.nanargmax(np.nanmean(W, axis=0)))
        mu, sd = zfit(cb["sB"][tr])
        Xf = ((cb["sB"][tr] - mu) / sd)[:, None]
        Xo = ((cb["sB"][te] - mu) / sd)[:, None]
        if with_h:
            H = hstd(Zs["tr"], tr)
            Xf, Xo = np.hstack([Xf, H[tr]]), np.hstack([Xo, H[te]])
        ledger.record("%s final" % name, pid[tr], pid[te])
        s = np.full(len(y), np.nan)
        s[te] = hgb(Xf, y[tr], Xo, HGB_GRID[g][0], HGB_GRID[g][1], seed)
        out[name] = {"s": s, "setting": list(HGB_GRID[g])}
    return out


def select_window(windows, y, pid, tr, folds, seed, ledger):
    """H_sel: the window whose H-alone within-question AUROC on the inner folds is highest. windows:
    {start: provider(fit_rows) -> Z}. Returns (start, {k: Z_k, "tr": Z_tr}, per-window scores)."""
    scores, cache = {}, {}
    for s0, prov in windows.items():
        Zk = {k: prov(tr[a]) for k, (a, b) in enumerate(folds)}
        W = np.full((len(folds), len(HSEL_GRID)), np.nan)
        for k, (a, b) in enumerate(folds):
            Rk, fk = tr[a], tr[b]
            H = hstd(Zk[k], Rk)
            ledger.record("H_sel window %s k=%d" % (s0, k), pid[Rk], pid[fk])
            for g, (sk,) in enumerate(lr_path(H[Rk], y[Rk], [H[fk]], HSEL_GRID, seed)):
                W[k, g] = within_auroc(sk, y[fk], pid[fk])
        scores[s0] = float(np.nanmax(np.nanmean(W, axis=0)))
        cache[s0] = Zk
    best = max(scores, key=lambda k: (scores[k], -abs(k - 16)))
    Zs = dict(cache[best])
    Zs["tr"] = windows[best](tr)
    return best, Zs, scores


# ---------------------------------------------------------------------------------------------
# one cell (arrays in, results out): used by the real run and by the self-test
# ---------------------------------------------------------------------------------------------

def within_question_perm(pid, rng):
    """A permutation of the rows that only exchanges rows of the same question."""
    perm = np.arange(len(pid))
    for q in np.unique(pid):
        idx = np.where(pid == q)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def _perm_stack(Zs, cb, y, pid, tr, te, folds, perm):
    """One permutation draw (own ledger; runs in a worker process)."""
    r = run_stack(Zs, cb, y, pid, tr, te, folds, Ledger(), perm=perm)
    return r["s"], r["C_H"]


def run_seed(D, cfg, mode, seed, log=print):
    """Everything one seed needs: its split, B, H bases, the permutation stacks and (full mode) every reader.
    Depends on the seed alone (the permutations draw from default_rng(1000 + seed)), so seeds can run as
    separate jobs and be merged by aggregate() with results identical to one sequential run."""
    y, pid = np.asarray(D["y"]), np.asarray(D["pid"])
    c = cfg["canonical"]
    ledger = Ledger()
    perm_s, perm_C = [], []
    t0 = time.time()
    tr, te = c["question_split"](D["is_known"], pid, len(y), seed)
    tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
    folds = grouped_folds(pid[tr])
    S, info = {}, {"seed": int(seed)}
    cb = crossfit_b(D["T"], y, pid, tr, te, folds, seed, ledger, refit=(mode == "full"))
    log("      seed %d: B cross-fitted (%.0fs)" % (seed, time.time() - t0))
    S["B"] = cb["sB"]
    info["B"] = cb["info"]
    if not passthrough_check(cb, te):
        raise AssertionError("passthrough check failed")
    Zs = {k: D["H"](tr[a]) for k, (a, b) in enumerate(folds)}
    Zs["tr"] = D["H"](tr)
    log("      seed %d: H bases fitted (%.0fs)" % (seed, time.time() - t0))
    rng = np.random.default_rng(1000 + int(seed))
    perms = [within_question_perm(pid, rng) for d in range(cfg["n_perm"])]
    if perms:
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=cfg.get("n_jobs", 1), backend="loky")(
            delayed(_perm_stack)(Zs, cb, y, pid, tr, te, folds, pm) for pm in perms)
        for d, (sp, C) in enumerate(out):
            perm_s.append(sp)
            perm_C.append(C)
        log("      seed %d: %d permutation draws (%.0fs)" % (seed, len(perms), time.time() - t0))
    if mode == "full":
        S["B_refit"] = cb["refit"]
        st = run_stack(Zs, cb, y, pid, tr, te, folds, ledger)
        S["BH"] = st["s"]
        info["BH"] = {k: v for k, v in st.items() if k != "s"}
        if st["w_B"] is not None and st["w_B"] < 0:
            raise AssertionError("w_B < 0")
        ha = run_h_alone(Zs, y, pid, tr, te, folds, seed, ledger)
        S["H"] = ha["s"]
        info["H"] = {k: v for k, v in ha.items() if k != "s"}
        nl = run_nonlinear(Zs, cb, y, pid, tr, te, folds, seed, ledger)
        S["boost_B"], S["boost_BH"] = nl["boost_B"]["s"], nl["boost_BH"]["s"]
        info["nonlinear"] = {k: v["setting"] for k, v in nl.items()}
        for name, drop in D.get("passage_drop", {}).items():
            S["B_" + name] = crossfit_b(D["T"], y, pid, tr, te, folds, seed, ledger, drop=drop)["sB"]
        if D.get("windows"):
            s0, Zsel, sc = select_window(D["windows"], y, pid, tr, folds, seed, ledger)
            st2 = run_stack(Zsel, cb, y, pid, tr, te, folds, ledger)
            S["BH_sel"] = st2["s"]
            S["H_sel"] = run_h_alone(Zsel, y, pid, tr, te, folds, seed, ledger)["s"]
            info["H_sel"] = {"start": int(s0), "window_scores": {str(k): v for k, v in sc.items()},
                             "C_H": st2["C_H"]}
        del Zs
    log("    seed %-3d B %.4f%s | %d perm draws | %.0fs" % (
        seed, within_auroc(S["B"][te], y[te], pid[te]),
        "" if mode != "full" else "  B+H %.4f (C_H %g)" % (within_auroc(S["BH"][te], y[te], pid[te]), info["BH"]["C_H"]),
        cfg["n_perm"], time.time() - t0))
    return {"seed": int(seed), "te": te, "info": info, "S": dict(S), "perm": list(perm_s), "perm_C": perm_C,
            "ledger_n": ledger.n}


def aggregate(D, cfg, mode, parts):
    """Section 6 outcomes from per-seed parts (one per seed, in cfg["seeds"] order)."""
    y, pid = np.asarray(D["y"]), np.asarray(D["pid"])
    if [pt["seed"] for pt in parts] != [int(x) for x in cfg["seeds"]]:
        raise AssertionError("parts do not match the seeds")
    n_perm = min(len(pt["perm"]) for pt in parts)
    if any(len(pt["perm"]) != n_perm for pt in parts):
        raise AssertionError("parts ran different numbers of permutation draws")
    draws = Draws(pid, cfg["n_boot"], seed=0)
    conf = lambda te: (D["conf"][0][te], D["conf"][1][te])
    points, boots = [], []
    for part in parts:
        te = part["te"]
        pt, bt = {}, {}
        for a, v in part["S"].items():
            pt[a], bt[a] = seed_metrics(draws, v[te], y[te], pid[te], conf(te))
        points.append(pt)
        boots.append(bt)
    pc = []
    for d in range(n_perm):
        pp, bb = [], []
        for i, part in enumerate(parts):
            te = part["te"]
            p1, b1 = seed_metrics(draws, part["perm"][d][te], y[te], pid[te], conf(te))
            pp.append({"B": points[i]["B"], "P": p1})
            bb.append({"B": boots[i]["B"], "P": b1})
        pc.append(contrast(pp, bb, "P", "B"))
    perm_C = [C for part in parts for C in part["perm_C"]]
    deltas = np.array([x["delta"] for x in pc])
    halfs = np.array([x.get("half90", np.nan) for x in pc])
    control = {} if not pc else {"n_draws": int(n_perm), "median_delta": float(np.median(deltas)),
               "p05_p95": [float(np.percentile(deltas, 5)), float(np.percentile(deltas, 95))],
               "median_half90": float(np.nanmedian(halfs)),
               "share_CH0": float(np.mean(np.asarray(perm_C) == 0.0)),
               "deltas": deltas.tolist(), "half90s": halfs.tolist(),
               "flag": bool(abs(np.median(deltas)) > 1.0)}
    res = {"control": control, "per_seed": [part["info"] for part in parts],
           "leakage_records": int(sum(part["ledger_n"] for part in parts)),
           "counts": [{k: points[i]["B"][k] for k in ("n_mixed", "n_pairs", "n_conf_pairs", "n_conf_questions")}
                      for i in range(len(points))]}
    if mode == "full":
        readers = list(points[0])
        res["readers"] = {a: {m: 100 * float(np.nanmean([p[a][m] for p in points]))
                              for m in ("within", "pooled", "top1", "conf")} for a in readers}
        res["contrasts"] = {"BH_minus_B": contrast(points, boots, "BH", "B"),
                            "boostBH_minus_boostB": contrast(points, boots, "boost_BH", "boost_B"),
                            "BH_minus_B_top1": contrast(points, boots, "BH", "B", "top1"),
                            "BH_minus_B_conf": contrast(points, boots, "BH", "B", "conf"),
                            "H_minus_B": contrast(points, boots, "H", "B")}
        if "BH_sel" in readers:
            res["contrasts"]["BHsel_minus_B"] = contrast(points, boots, "BH_sel", "B")
    res["_scores"] = {"perm": {d: [part["perm"][d] for part in parts] for d in range(n_perm)},
                      "S": [{a: v.astype(np.float32) for a, v in part["S"].items()} for part in parts]}
    return res


def run_cell(D, cfg, mode, log=print):
    """D: y, pid, is_known, T (TextInputs), H (provider: fit rows -> Z for all rows), conf (nll_mean, sib),
    passage_drop {"no_passage": names, "no_span": names} or {}, windows (H_sel providers) or None.
    cfg: seeds, n_boot, n_perm, split (canonical question_split). mode: "null" or "full"."""
    return aggregate(D, cfg, mode, [run_seed(D, cfg, mode, sd, log) for sd in cfg["seeds"]])


# ---------------------------------------------------------------------------------------------
# real data: section 3 gates and loading
# ---------------------------------------------------------------------------------------------

def check_inputs(model_folder, dataset, data_dir, man):
    """Section 3 gates 1-2 against W2-E1's report (closing rule of W2-E1 section 14). Returns digests."""
    pdir = os.path.join(HERE, "results", PROV_DIR[dataset])
    rep = json.load(open(os.path.join(pdir, "provenance_%s.json" % model_folder)))
    cell = rep["cells"].get(dataset)
    if cell is None:
        raise SystemExit("GATE: no W2-E1 report for %s/%s in %s" % (model_folder, dataset, pdir))
    r = cell["replay"]
    ok = (cell["files"]["pass"] and r["text"]["pass"] and r["likelihood"]["pass"] and r["coverage_complete"]
          and all(v["caught"] for v in r["controls"].values())
          and r["features"]["margin_own_minus_best_sibling"]["min"] > 0)
    if not ok:
        raise SystemExit("GATE: %s/%s fails W2-E1's closing rule" % (model_folder, dataset))
    paths = {"sequences": "%s_sequences_v1.pt", "features": "%s_phase2_features.npz",
             "likelihoods": "%s_answer_nll.npz"}
    dig = {}
    for k, f in paths.items():
        dig[k] = sha256_file(os.path.join(data_dir, model_folder, f % dataset))
        if dig[k] != cell["inputs_sha256"][k]:
            raise SystemExit("GATE: %s digest differs from W2-E1's report" % k)
    ref = np.load(os.path.join(pdir, "manifest_%s_%s.npz" % (model_folder, dataset)))
    for k in ("key", "text_key", "prompt_id", "label", "n_tokens"):
        if not np.array_equal(ref[k], man[k]):
            raise SystemExit("GATE: manifest column %s differs from W2-E1's" % k)
    return dig, ref["nll"]


def load_cell(model_folder, dataset, data_dir, with_windows):
    import torch
    m = mods()
    s97, s98, s94, s61, s44 = m["s97"], m["s98"], m["s94"], m["s61"], m["s44"]
    seq = torch.load(os.path.join(data_dir, model_folder, "%s_sequences_v1.pt" % dataset), weights_only=False)
    man = s97.build_manifest(seq)
    texts = [str(t) for t in seq["decoded_text"]]
    del seq
    dig, ref_nll = check_inputs(model_folder, dataset, data_dir, man)
    ev = s98.load_evidence(s98.out_path(data_dir, model_folder, dataset), man)      # gate 3
    feats, y, pid, is_known = s44.load_new_dataset(dataset, data_dir, model_folder, condition=CONDITION)
    if not (np.array_equal(np.asarray(y), man["label"]) and np.array_equal(np.asarray(pid), man["prompt_id"])):
        raise SystemExit("GATE: feature file rows differ from the manifest")
    nll, ntok = s94.load_answer_nll(data_dir, model_folder, dataset, pid)
    if not np.array_equal(np.nan_to_num(nll, nan=-1.0), np.nan_to_num(ref_nll, nan=-1.0)):
        raise SystemExit("GATE: likelihoods differ from W2-E1's manifest")
    names = list(ev["evidence_names"])
    qmap = {int(q): i for i, q in enumerate(ev["q_pid"])}
    q = ev["q_emb"][[qmap[int(p)] for p in pid]]
    a = ev["a_emb"]
    meaning = np.hstack([a, q * a, np.abs(q - a)]).astype(np.float32)
    evid = np.hstack([ev["evidence"], nll[:, None], (nll * ntok)[:, None]])
    T = TextInputs(texts, meaning, evid, names + ["nll_mean", "nll_total"])
    spec = s44.CONDITION_SPECS[CONDITION]
    cache = {}

    def H(fit):
        key = hashlib.sha1(np.asarray(fit, dtype=np.int64).tobytes()).hexdigest()
        if key not in cache:
            cache.clear()
            cache[key] = s61.build("flat_pca", feats, spec, np.asarray(fit), 0).astype(np.float32)
        return cache[key]

    conf = (nll, ev["evidence"][:, names.index("sib_rougeL_mean")])
    passage_drop = {}
    if dataset in s98.PASSAGE_DATASETS:
        passage_drop = {"no_passage": s98.PASSAGE_NAMES, "no_span": s98.SPAN_MATCH_NAMES}
    windows = None
    if with_windows:
        windows = load_windows(model_folder, dataset, data_dir, y, pid, spec)
    D = {"y": np.asarray(y), "pid": np.asarray(pid), "is_known": is_known, "T": T, "H": H, "conf": conf,
         "passage_drop": passage_drop, "windows": windows, "key": man["key"]}
    return D, dig


def load_windows(model_folder, dataset, data_dir, y, pid, spec):
    """H_sel candidates: 64's pre-registered window starts, from 57's all-layer files. None if not stored."""
    s64 = _load("s64", "64_window_sweep.py")
    in_dir = os.path.abspath(os.path.join(data_dir, "..", "data-alllayers"))
    if not os.path.exists(os.path.join(in_dir, model_folder, "%s_alllayers.npz" % dataset)):
        return None
    raw, y57, pid57 = s64.load_alllayers(in_dir, model_folder, dataset)
    if not (np.array_equal(np.asarray(y57).astype(int), y) and np.array_equal(np.asarray(pid57).astype(np.int64), pid)):
        raise SystemExit("all-layer rows differ from the feature file")
    s61 = mods()["s61"]
    out = {}
    for s0 in s64.STARTS[model_folder]:
        def prov(fit, s0=s0):
            f = s64.window_feats(raw, s0)
            return s61.build("flat_pca", f, spec, np.asarray(fit), 0).astype(np.float32)
        out[s0] = prov
    return out


def cell_paths(model_folder, dataset, out_dir):
    return {k: os.path.join(out_dir, "%s_%s_%s" % (k, model_folder, dataset)) for k in ("null", "iv")}


def part_path(model_folder, dataset, out_dir, seed):
    return os.path.join(out_dir, "parts", "%s_%s_seed%d.pkl" % (model_folder, dataset, seed))


def run_real(model_folder, dataset, data_dir, out_dir, mode, seeds=None, n_perm=N_PERM, part=None, merge=False):
    """mode "null" or "full". part=seed: run that one seed (full mode) and save it under parts/.
    merge=True: read every seed's part, aggregate, write the cell's iv json exactly as a one-job run would."""
    import pickle
    t0 = time.time()
    c = canonical()
    os.makedirs(out_dir, exist_ok=True)
    P = cell_paths(model_folder, dataset, out_dir)
    D, dig = load_cell(model_folder, dataset, data_dir, with_windows=(mode == "full" and not merge))
    print("[%s/%s] %s mode%s | %d answers | %d questions | loaded in %.0fs" % (
        model_folder, dataset, mode, " (seed %d part)" % part if part is not None else " (merge)" if merge else "",
        len(D["y"]), len(np.unique(D["pid"])), time.time() - t0), flush=True)
    n_jobs = max(1, min(n_perm, int(os.environ.get("SLURM_CPUS_PER_TASK") or 1) // 2))
    cfg = {"canonical": c, "seeds": seeds or c["seeds"], "n_boot": N_BOOT, "n_perm": n_perm, "n_jobs": n_jobs}

    if part is not None:
        r = run_seed(D, cfg, "full", int(part), log=lambda s: print(s, flush=True))
        r.update({"script_sha256": SCRIPT_SHA256, "inputs_sha256": dig, "n_perm": n_perm,
                  "model_folder": model_folder, "dataset": dataset, "elapsed_seconds": round(time.time() - t0, 1)})
        dst = part_path(model_folder, dataset, out_dir, int(part))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        pickle.dump(r, open(dst + ".tmp", "wb"), protocol=4)
        os.replace(dst + ".tmp", dst)
        print("wrote %s (%.0fs)" % (dst, time.time() - t0), flush=True)
        return

    null = None
    if merge:
        parts = []
        for sd in cfg["seeds"]:
            pp = part_path(model_folder, dataset, out_dir, int(sd))
            if not os.path.exists(pp):
                raise SystemExit("part missing: %s" % pp)
            parts.append(pickle.load(open(pp, "rb")))
        for k in ("inputs_sha256", "script_sha256", "n_perm"):
            vals = {str(pt[k]) for pt in parts}
            if len(vals) != 1:
                raise SystemExit("parts disagree on %s: %s" % (k, sorted(vals)))
        if parts[0]["inputs_sha256"] != dig:
            raise SystemExit("parts were computed on other inputs")
        cfg["n_perm"] = n_perm = parts[0]["n_perm"]
        res = aggregate(D, cfg, mode, parts)
        script_sha = parts[0]["script_sha256"]
        elapsed = {"parts_seconds": [pt["elapsed_seconds"] for pt in parts]}
    else:
        if mode == "full" and os.path.exists(P["null"] + ".json"):     # reuse a matching null pilot's control
            null = json.load(open(P["null"] + ".json"))
            if null["seeds"] == list(cfg["seeds"]) and null["inputs_sha256"] == dig:
                cfg["n_perm"] = 0
            else:
                null = None
        res = run_cell(D, cfg, mode, log=lambda s: print(s, flush=True))
        script_sha, elapsed = SCRIPT_SHA256, {}
    if mode == "full":
        if null is not None:
            res["control"] = null["control"]
            res["control"]["source"] = "null pilot (%s.json)" % os.path.basename(P["null"])
        else:
            res["control"]["source"] = "drawn in per-seed parts (merged)" if merge else "drawn in this run"
        obs = res["contrasts"]["BH_minus_B"]["delta"]
        dl = np.asarray(res["control"]["deltas"])
        res["control"]["p_value"] = float((1 + np.sum(dl >= obs)) / (1 + len(dl)))
    sc = res.pop("_scores")
    base = {"model_folder": model_folder, "dataset": dataset, "mode": mode, "script_sha256": script_sha,
            "inputs_sha256": dig, "seeds": list(cfg["seeds"]), "n_boot": N_BOOT, "n_perm": int(n_perm),
            "design": "docs/wave2/W2-E2_design.md v3", "elapsed_seconds": round(time.time() - t0, 1)}
    base.update(elapsed)
    if mode == "null":
        json.dump(dict(base, **res, complete=True), open(P["null"] + ".json", "w"), indent=1)
        print("wrote %s.json | null median half-width %.2f pts | median perm delta %+.2f"
              % (P["null"], res["control"]["median_half90"], res["control"]["median_delta"]), flush=True)
        return
    np.savez_compressed(P["iv"] + "_predictions.npz", key=D["key"],
                        **{"%s__seed%d" % (a, sd): v for sd, S in zip(cfg["seeds"], sc["S"]) for a, v in S.items()})
    json.dump(dict(base, **res, complete=True), open(P["iv"] + ".json", "w"), indent=1)
    bh = res["contrasts"]["BH_minus_B"]
    print("wrote %s.json | B+H - B %+.2f [90%%: %+.2f, %+.2f] | perm p %.3f"
          % (P["iv"], bh["delta"], bh["ci90"][0], bh["ci90"][1], res["control"]["p_value"]), flush=True)


def gate_cells(out_dir):
    sv = json.load(open(os.path.join(out_dir, "survey.json")))["cells"]
    out = []
    for mo in MODELS:
        for ds in DATASETS:
            c = sv.get("%s/%s" % (mo, ds), {})
            if ds != "nq_open" or c.get("mixed", 0) >= MIN_GATE_MIXED:
                out.append((mo, ds))
    return out


def fix_margin(out_dir):
    path = os.path.join(out_dir, "margin.json")
    if os.path.exists(path):
        raise SystemExit("%s exists; the margin is fixed once" % path)
    gc = gate_cells(out_dir)
    hw, per = [], {}
    for mo, ds in gc:
        p = cell_paths(mo, ds, out_dir)["null"] + ".json"
        if not os.path.exists(p):
            raise SystemExit("null pilot missing for gate cell %s/%s" % (mo, ds))
        h = json.load(open(p))["control"]["median_half90"]
        hw.append(h)
        per["%s/%s" % (mo, ds)] = h
    r = margin_rule(hw)
    r.update({"half_widths": per, "rule": "m = 2.0 if null 90%% half-width <= %.1f in >= 2/3 of gate cells, else 3.0"
              % HALF_WIDTH_MAX, "script_sha256": SCRIPT_SHA256, "fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    json.dump(r, open(path, "w"), indent=1)
    print(json.dumps(r, indent=1))


def summarize(out_dir):
    """Every finished cell's contrasts, side by side. No margin, no labels: interpretation comes after
    looking at the numbers (the decision helpers above stay available for that)."""
    rows = {}
    print("%-22s %-10s %6s  %-26s %-26s %-26s %6s  %s" % ("model", "dataset", "B", "B+H - B [90%]",
          "boost B+H - boost B", "H - B", "perm p", "C_H per seed"))
    f = lambda x: "%+.2f [%+.2f, %+.2f]" % (x["delta"], x["ci90"][0], x["ci90"][1])
    for mo in MODELS:
        for ds in DATASETS:
            p = cell_paths(mo, ds, out_dir)["iv"] + ".json"
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            C = d["contrasts"]
            chs = [ps["BH"]["C_H"] for ps in d["per_seed"]]
            print("%-22s %-10s %6.2f  %-26s %-26s %-26s %6.3f  %s" % (
                mo, ds, d["readers"]["B"]["within"], f(C["BH_minus_B"]), f(C["boostBH_minus_boostB"]),
                f(C["H_minus_B"]), d["control"]["p_value"], chs))
            rows["%s/%s" % (mo, ds)] = {"B_within": d["readers"]["B"]["within"], "contrasts": C,
                                         "control": {k: d["control"][k] for k in ("median_delta", "p05_p95", "p_value")},
                                         "C_H_per_seed": chs}
    json.dump(rows, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------
# self-test (synthetic)
# ---------------------------------------------------------------------------------------------

def synthetic(n_q, h_gain, text_gain, seed, n_beam=10, d_h=12):
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n_q), n_beam)
    rate = rng.beta(1.2, 1.2, n_q)[pid]
    y = (rng.random(len(pid)) < rate).astype(int)
    latent_t = rng.normal(size=len(pid))
    latent_h = rng.normal(size=len(pid))
    # wrong answers: text cue (seen by B) plus a separate cue only H sees
    ev = np.column_stack([text_gain * y + latent_t, rng.normal(size=len(pid)), rng.normal(size=len(pid))])
    H = rng.normal(size=(len(pid), d_h))
    H[:, 0] += h_gain * y + 0.3 * latent_h
    words = np.array(["alpha", "beta", "gamma", "delta", "eps", "zeta"])
    texts = [" ".join(rng.choice(words, 3)) for _ in range(len(pid))]
    meaning = rng.normal(size=(len(pid), 6))
    T = TextInputs(texts, meaning, ev, ["e0", "e1", "e2"])
    nll = -ev[:, 0] + rng.normal(size=len(pid))
    sib = rng.random(len(pid))
    known = np.zeros(len(pid), dtype=bool)
    for q in range(n_q):
        known[pid == q] = (y[pid == q] == 0).any()
    return {"y": y, "pid": pid, "is_known": known, "T": T, "H": lambda fit, H=H: H, "conf": (nll, sib),
            "passage_drop": {}, "windows": None, "key": np.arange(len(pid))}


def self_test():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)
        ok = ok and bool(cond)

    # decision logic
    check(cell_outcome({"delta": 3.0, "lb975": 0.5, "ci90": [1.0, 5.0]}, 2.0) == "adds", "adds")
    check(cell_outcome({"delta": 0.2, "lb975": -1.2, "ci90": [-1.0, 1.4]}, 2.0) == "adds nothing", "adds nothing")
    check(cell_outcome({"delta": 1.0, "lb975": -2.5, "ci90": [-2.1, 3.0]}, 2.0) == "inconclusive", "inconclusive")
    check(cell_outcome({"delta": 1.5, "lb975": 0.2, "ci90": [0.5, 2.5]}, 2.0) == "inconclusive",
          "significant but below m is not 'adds'")
    check(dataset_outcome("adds", "adds nothing") == "model-dependent", "model-dependent")
    check(dataset_outcome("adds", "inconclusive") == "inconclusive", "adds + inconclusive = inconclusive")
    check(closed_book("H adds", "H adds nothing") == "dataset-dependent", "closed-book split = dataset-dependent")
    check(contradiction("adds nothing", {"delta": 2.5, "lb975": 0.3}, 2.0), "contradiction: LR none, NL adds")
    check(not contradiction("adds nothing", {"delta": -0.4, "lb975": -2.0}, 2.0), "near-zero opposite sign is fine")
    check(contradiction("adds", {"delta": -0.1, "lb975": -1.0}, 2.0), "contradiction: LR adds, NL <= 0")
    gcs = [(mo, ds) for mo in MODELS for ds in DATASETS]
    pat = {(mo, ds): {"outcome": "adds" if ds == "truthfulqa" else "adds nothing", "contradiction": False}
           for mo, ds in gcs}
    g = storyline_gate(pat, gcs)
    check(g["gate"] == "STRONG" and g["regimes"]["closed-book"] == "dataset-dependent",
          "agents' example (TQA adds, NQ+TyDi nothing) is STRONG, closed-book dataset-dependent")
    pat2 = dict(pat)
    pat2[(MODELS[0], "tydiqa_gp")] = {"outcome": "inconclusive", "contradiction": False}
    pat2[(MODELS[1], "tydiqa_gp")] = {"outcome": "inconclusive", "contradiction": False}
    check(storyline_gate(pat2, gcs)["gate"] == "STRONG", "4/6 decisive, 2/3 datasets: STRONG (scoped headline)")
    pat3 = dict(pat2)
    pat3[(MODELS[0], "nq_open")] = {"outcome": "inconclusive", "contradiction": False}
    check(storyline_gate(pat3, gcs)["gate"] == "WEAK", "3/6 decisive: WEAK")
    pat4 = dict(pat)
    pat4[(MODELS[0], "nq_open")] = {"outcome": "adds nothing", "contradiction": True}
    check(storyline_gate(pat4, gcs)["gate"] == "WEAK", "a reader contradiction makes it WEAK")
    check(margin_rule([1.2, 1.4, 1.6, 1.0, 1.3, 2.0])["m"] == 2.0, "margin 2.0 at 4/6 within 1.5")
    check(margin_rule([1.2, 1.6, 1.6, 1.0, 1.7, 2.0])["m"] == 3.0, "margin 3.0 at 2/6 within 1.5")

    # stack objective gradient
    rng = np.random.default_rng(0)
    zB, H, yy = rng.normal(size=50), rng.normal(size=(50, 4)), (rng.random(50) < 0.4).astype(int)
    t, w = np.where(yy == 1, 1.0, -1.0), balanced_weights(yy)
    th = rng.normal(size=6)
    v, gr = stack_objective(th, zB, H, t, w, 0.7)
    num = np.array([(stack_objective(th + e, zB, H, t, w, 0.7)[0] - stack_objective(th - e, zB, H, t, w, 0.7)[0]) / 2e-6
                    for e in np.eye(6) * 1e-6])
    check(np.allclose(gr, num, atol=1e-4), "stack gradient matches finite differences")
    th = stack_fit(zB - 5 * (yy == 1), H, yy, 1e-3)
    check(th[1] >= 0, "w_B is bounded at >= 0 even when B points the wrong way")

    # leakage ledger
    L = Ledger()
    try:
        L.record("x", np.array([1, 2]), np.array([2, 3]))
        check(False, "ledger catches an overlapping fit")
    except AssertionError:
        check(True, "ledger catches an overlapping fit")

    # gate 3 tamper is covered by 98's self-test (load_evidence); gates 1-2 by check_inputs on real files.
    c = canonical()

    def cfg(n_perm):
        return {"canonical": c, "seeds": [42, 0, 1], "n_boot": 400, "n_perm": n_perm}

    t0 = time.time()
    r = run_cell(synthetic(500, 1.6, 1.0, 1), cfg(4), "full", log=lambda s: None)
    bh = r["contrasts"]["BH_minus_B"]
    print("    planted H: B %.1f, B+H %+.2f [%.2f, %.2f], H alone %.1f (%.0fs)" % (
        r["readers"]["B"]["within"], bh["delta"], bh["ci90"][0], bh["ci90"][1], r["readers"]["H"]["within"],
        time.time() - t0))
    check(cell_outcome(bh, 2.0) == "adds", "a planted hidden-state signal is detected as 'adds'")
    check(r["control"]["flag"] is False, "permutation control lands near 0 with a real H signal")

    r2 = run_cell(synthetic(1200, 0.5, 1.0, 3), cfg(0), "full", log=lambda s: None)
    b2 = r2["contrasts"]["BH_minus_B"]
    print("    small H:   B+H %+.2f [%.2f, %.2f]" % (b2["delta"], b2["ci90"][0], b2["ci90"][1]))
    check(2.0 <= b2["delta"] <= 4.0 and cell_outcome(b2, 2.0) == "adds",
          "a planted hidden-state signal of 2-3 points is detected as 'adds'")

    r0 = run_cell(synthetic(500, 0.0, 1.0, 2), cfg(4), "full", log=lambda s: None)
    b0 = r0["contrasts"]["BH_minus_B"]
    print("    null H:    B %.1f, B+H %+.2f [%.2f, %.2f], H alone %.1f, perm median %+.2f" % (
        r0["readers"]["B"]["within"], b0["delta"], b0["ci90"][0], b0["ci90"][1], r0["readers"]["H"]["within"],
        r0["control"]["median_delta"]))
    check(r0["readers"]["B"]["within"] > 65, "a planted text signal is found by B")
    check(abs(r0["readers"]["H"]["within"] - 50) < 5, "a null H reads near chance alone")
    check(cell_outcome(b0, 2.0) != "adds", "a null H is never 'adds'")
    check(abs(r0["control"]["median_delta"]) <= 1.0, "permutation control on a null lands near 0")
    check(r0["leakage_records"] > 0, "every fit went through the leakage ledger")
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--null", action="store_true")
    p.add_argument("--fix-margin", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--model_folder")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="timing runs only")
    p.add_argument("--n-perm", type=int, default=N_PERM, help="permutation-control draws per seed")
    p.add_argument("--part", type=int, default=None, help="run one seed only and save it under parts/")
    p.add_argument("--merge", action="store_true", help="aggregate the per-seed parts into the cell's result")
    a = p.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.fix_margin:
        fix_margin(a.out_dir)
        return
    if a.summarize:
        summarize(a.out_dir)
        return
    if not (a.model_folder and a.dataset):
        p.error("--model_folder and --dataset are required")
    data_dir = a.data_dir
    if data_dir is None:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    run_real(a.model_folder, a.dataset, data_dir, a.out_dir, "null" if a.null else "full", a.seeds,
             n_perm=a.n_perm, part=a.part, merge=a.merge)


if __name__ == "__main__":
    main()
