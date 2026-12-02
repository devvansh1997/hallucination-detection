"""
95_tucker_gap.py -- why does logistic regression on the Tucker-2 core lose to flat PCA? (CPU)

THE FINDING. On the 4 short-QA cells, logistic regression on the Tucker-2 core (layer rank 5, 5, 4; 64
hidden directions) scores 3.1 to 9.4 pooled AUROC points below logistic regression on flat PCA at the same
width, although a forest scores the same on both. In Wave 1 I tried two explanations at the default C = 1,
found that neither closed the gap, and guessed at a third. The three agents had asked for a proper test.
This is that test. Every reader is tuned on a wide grid (93), and reports when its choice is at an end.

VARIANTS (features fitted on training questions only)
  flat              flat PCA, 896 features: the reference
  core_5x64         the Tucker-2 core as reported (61's own function)
  sliced_5x64       the same ranks cut from my own decomposition. (1, 320) is compared with this one, so both come
                    from one decomposition and have the same total width, 896
  layers_k          my sliced core with k layer patterns and 64 hidden directions, k = 1, 2, 3, 5, 7, all
                    (DeepSeek: does the layer rank bind?)
  core_1x320        1 layer pattern, 320 hidden directions (256 for the update block): same total width, 896
                    (Google: "feature-rank starvation")
  centred_5x64, centred_1x320   the same after removing the training mean of every entry (Google, GPT)
READOUTS
  std               standardise, then ridge logistic regression, C tuned (all variants)
  none, whiten      core_5x64 without standardising, and after whitening its training covariance with
                    shrinkage (Google, GPT)
  C1                the default C = 1, standardised, for flat and core_5x64: the Wave 1 reading
DIAGNOSTICS on the flat reader's weights (DeepSeek, GPT)
  layer_rank        participation ratio of the flat weight matrix per block, layers x hidden size
                    (1 = one layer pattern, up to 9)
  inside, outside   the flat weights projected onto the span of the centred 5x64 Tucker bases, and what is
                    left: how well each half alone ranks the test answers

INTERVALS. 2,000 question draws of the difference averaged over the 5 seeds, fitted models fixed (92).

RULES (fixed before the run; "points" = pooled AUROC x 100; a cell is one model x dataset, 4 in all)
  gap0 = flat_C1 minus core_5x64_C1.  gapT = flat minus core_5x64, both std and tuned.
  R1 regularisation     1 - gapT / gap0 >= 0.5 in >= 3 cells: most of the gap was the untuned C
  R2 hidden directions  core_1x320 minus sliced_5x64, tuned, >= 1.0 with the interval above 0 in >= 3 cells
  R3 layer rank         layers_all minus layers_5, tuned, >= 1.0 with the interval above 0 in >= 3 cells
  R4 preprocessing      better of none / whiten minus std on core_5x64, >= 1.0 and interval above 0 in >= 3 cells
  R5 information outside the Tucker span   the "outside" half alone scores >= 55 pooled in >= 3 cells
  Several rules can hold. If none does, the gap is unexplained by these tests and is reported so.

Usage:
  python 95_tucker_gap.py --self-test
  python 95_tucker_gap.py --dataset tydiqa_gp --model_folder qwen-2.5-7b-instruct
  python 95_tucker_gap.py --summarize          read every finished cell and apply the rules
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
DEFAULT_OUT = os.path.join(HERE, "results", "tucker_gap")
CONDITION = "triple_concat"
N_BOOT = 2000
BLOCKS = (("core", 5, 64, 320), ("static", 5, 64, 320), ("velocity", 4, 64, 256))  # (key, r_L, r_d, r_d of the 1-pattern variant)
SWEEP = (1, 2, 3, 5, 7, 99)                          # 99 = every layer pattern the block has


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mods = {}


def mods():
    if not _mods:
        _mods["s92"] = _load("s92", "92_text_and_forest.py")
        _mods["s93"] = _load("s93", "93_tuned_readers.py")
        m = _mods["s92"].mods()
        _mods.update({"s61": m["s61"], "s26": m["s26"], "s44": m["s44"], "s43": m["s61"].mods()["s43"]})
    return _mods


# ---------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------

def block_cores(X_raw, tr, seed, r_dmax):
    """(Xs, {centred: G}) for one block. Xs: 61's robust-scaled tensor. G: (N, L, r_dmax) Tucker coordinates
    with every layer pattern and r_dmax hidden directions, so any smaller core is a slice. centred=True removes
    the training mean of every entry before the bases are computed, as flat PCA does."""
    s43 = mods()["s43"]
    Xs = s43.robust_scale_3d(X_raw, tr).astype(np.float32)
    out = {}
    for centred in (False, True):
        Y = Xs - Xs[tr].mean(axis=0, keepdims=True).astype(np.float32) if centred else Xs
        U_L, U_D = s43.compute_ul_ud_randomized(Y[tr], Xs.shape[1], min(r_dmax, Xs.shape[2]), seed)
        G = np.einsum("nld,lr->nrd", Y @ U_D, U_L).astype(np.float32)
        out[centred] = (G, U_L, U_D)
    return Xs, out


def slice_core(G, r_l, r_d):
    """(N, r_l * r_d) core of the first r_l layer patterns and r_d hidden directions, row-major."""
    r_l = min(r_l, G.shape[1])
    r_d = min(r_d, G.shape[2])
    return G[:, :r_l, :r_d].reshape(len(G), -1)


def flat_block(Xs, tr, k, seed):
    """61.reduce_flat_pca on an already scaled block, keeping the basis: (scores, mu, components)."""
    s61 = mods()["s61"]
    M = Xs.reshape(len(Xs), -1)
    mu, comp = s61._fit_pca(M[tr], k, seed)
    return (M - mu) @ comp, mu.ravel(), comp


def whiten(Xa, Xb, ridge=0.1):
    """Standardise, then divide by the square root of the training covariance, shrunk toward its mean
    eigenvalue so near-empty directions are not blown up."""
    s93 = mods()["s93"]
    Za, Zb = s93.standardise(Xa, Xb)
    e, V = np.linalg.eigh(np.cov(Za, rowvar=False))
    e = np.maximum(e, 0.0)
    T = V / np.sqrt(e + ridge * e.mean())
    return Za @ T, Zb @ T


# ---------------------------------------------------------------------------------------------
# one seed
# ---------------------------------------------------------------------------------------------

def effective_rank(A):
    """Participation ratio (sum of squares)^2 / sum of fourth powers of the singular values."""
    s = np.linalg.svd(A, compute_uv=False) ** 2
    return float(s.sum() ** 2 / (s ** 2).sum())


def flat_diagnostics(flat_parts, cores, w_std, sd, Xs_by_block, tr, te, y, pid, c, flat_scores=None):
    """flat_parts: per block (scores, mu, comp); w_std: the flat reader's weights on standardised scores.
    Maps the weights back to layers x hidden size, reports their layer rank, and scores the test answers with
    the part inside the centred 5x64 Tucker span and with the rest."""
    s93 = mods()["s93"]
    inside = np.zeros(len(te))
    outside = np.zeros(len(te))
    rank, k0, w2_in, w2_out = {}, 0, 0.0, 0.0
    for b, (key, r_l, r_d, _) in enumerate(BLOCKS):
        sc, mu, comp = flat_parts[b]
        k = sc.shape[1]
        L, F = Xs_by_block[b].shape[1:]
        A = (comp @ (w_std[k0:k0 + k] / sd[k0:k0 + k])).reshape(L, F)
        rank[key] = {"layer_rank_of_flat_weights": effective_rank(A), "layers": int(L)}
        _, U_L, U_D = cores[b][True]
        UL, UD = U_L[:, :r_l].astype(np.float64), U_D[:, :r_d].astype(np.float64)
        Ain = UL @ (UL.T @ A @ UD) @ UD.T
        Aout = A - Ain
        w2_in += float((Ain ** 2).sum())
        w2_out += float((Aout ** 2).sum())
        X = Xs_by_block[b][te].reshape(len(te), -1).astype(np.float64) - mu
        inside += X @ Ain.ravel()
        outside += X @ Aout.ravel()
        k0 += k
    out = {"layer_rank": rank, "share_of_squared_weight_outside": w2_out / (w2_in + w2_out + 1e-12)}
    if flat_scores is not None:
        # the two halves must add up to the flat reader they came from; anything else is a bug in this function
        out["corr_of_halves_with_flat_reader"] = float(np.corrcoef(inside + outside, flat_scores)[0, 1])
    for name, s in (("inside", inside), ("outside", outside)):
        p, w = s93.score_pair(c, s, y[te], pid[te])
        out[name] = {"pooled": p, "within": w}
    return out


def qa_seed(feats, y, pid, tr, te, seed, c, log=print):
    m, s93 = mods(), mods()["s93"]
    s61 = m["s61"]
    spec = m["s44"].CONDITION_SPECS[CONDITION]
    t0 = time.time()
    Xs_by_block, cores, flat_parts = [], [], []
    for i, (key, r_l, r_d, r_wide) in enumerate(BLOCKS):
        Xs, C = block_cores(feats[key], tr, seed + i, r_wide)
        Xs_by_block.append(Xs)
        cores.append(C)
        flat_parts.append(flat_block(Xs, tr, r_l * r_d, seed + i))
    log("      decompositions done (%.0fs)" % (time.time() - t0), flush=True)
    flat = np.concatenate([p[0] for p in flat_parts], axis=1)

    def core(centred, dims):
        return np.concatenate([slice_core(cores[b][centred][0], dims[b][0], dims[b][1])
                               for b in range(len(BLOCKS))], axis=1)
    base = [(b[1], b[2]) for b in BLOCKS]
    wide = [(1, b[3]) for b in BLOCKS]
    sweep = {k: [(min(k, cores[b][False][0].shape[1]), 64) for b in range(len(BLOCKS))] for k in SWEEP}
    X = {"flat": flat, "core_5x64": s61.build("hosvd", feats, spec, tr, seed),
         "sliced_5x64": core(False, base), "core_1x320": core(False, wide),
         "centred_5x64": core(True, base), "centred_1x320": core(True, wide)}
    for k, dims in sweep.items():
        X["layers_%s" % ("all" if k == 99 else k)] = core(False, dims)

    S, info = {}, {"widths": {n: int(v.shape[1]) for n, v in X.items()}}
    grid, ytr, ptr = s93.C_GRID, y[tr], pid[tr]

    def record(name, t, extra=None):
        for crit in ("within", "pooled"):
            S["%s__%s" % (name, crit[0])] = t[crit]["scores"]
        info[name] = {"C_within": t["within"]["value"], "edge_within": t["within"]["edge"],
                      "C_pooled": t["pooled"]["value"], "edge_pooled": t["pooled"]["edge"]}
        if "weak_end" in (t["within"]["edge"], t["pooled"]["edge"]):
            log("      WEAK END %s: within C=%g (%s), pooled C=%g (%s)"
                % (name, t["within"]["value"], t["within"]["edge"], t["pooled"]["value"], t["pooled"]["edge"]),
                flush=True)
        if extra:
            info[name].update(extra)

    for name, Xv in X.items():
        t = s93.tuned(s93.point_path, grid, Xv[tr], ytr, ptr, Xv[te], c, seed=seed)
        record(name, t)
    record("core_5x64_none", s93.tuned(s93.point_path, grid, X["core_5x64"][tr], ytr, ptr,
                                       X["core_5x64"][te], c, seed=seed, scale=False))
    record("core_5x64_whiten", s93.tuned(s93.point_path, grid, X["core_5x64"][tr], ytr, ptr,
                                         X["core_5x64"][te], c, seed=seed, transform=whiten))
    log("      tuned readers done (%.0fs)" % (time.time() - t0), flush=True)

    # the Wave 1 reading: standardised, C = 1
    for name in ("flat", "core_5x64"):
        Za, Zb = s93.standardise(X[name][tr], X[name][te])
        S["%s_C1__x" % name] = s93.point_path(Za, ytr, ptr, Zb, (1.0,), seed)[0]

    # diagnostics of the flat reader at the setting tuned for the pooled score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(flat[tr])
    clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed,
                             C=info["flat"]["C_pooled"]).fit(sc.transform(flat[tr]), ytr)
    diag = flat_diagnostics(flat_parts, cores, clf.coef_.ravel(), sc.scale_, Xs_by_block, tr, te, y, pid, c,
                            flat_scores=S["flat__p"])
    return S, info, diag


def pair_list(names):
    """Differences worth an interval: every variant against flat, at matched tuning, pooled and within."""
    out = []
    for n in names:
        if n == "flat" or n.endswith("_C1__x"):
            continue
        out.append(("flat", n))
    return out


# ---------------------------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------------------------

def run_qa(dataset, model_folder, data_dir, out_dir):
    m = mods()
    s92 = m["s92"]
    c = m["s93"].canonical()
    t0 = time.time()
    feats, y, pid, is_known = m["s44"].load_new_dataset(dataset, data_dir, model_folder, condition=CONDITION)
    y, pid = np.asarray(y, dtype=int), np.asarray(pid)
    n = len(y)
    print("  [%s/%s] %d answers, %d questions, %.1f%% hallucinated (%.0fs)"
          % (model_folder, dataset, n, len(np.unique(pid)), 100 * y.mean(), time.time() - t0), flush=True)
    draws = s92.QuestionDraws(pid, N_BOOT, seed=0)
    points, boots, per_seed, diags = [], [], [], []
    for seed in c["seeds"]:
        tr, te = c["question_split"](is_known, pid, n, seed)
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        S, info, diag = qa_seed(feats, y, pid, tr, te, seed, c)
        pt, bt = s92.score_unit(c, draws, S, tuple(S), y[te], pid[te])
        points.append(pt)
        boots.append(bt)
        diags.append(dict(diag, seed=int(seed)))
        per_seed.append({"seed": int(seed), "chosen": info})
        print("    seed %-3d flat C1 %.4f tuned %.4f | core 5x64 C1 %.4f tuned %.4f | core 1x320 tuned %.4f "
              "| layers_all tuned %.4f | outside-span flat AUROC %.4f  (%.0fs)"
              % (seed, pt["flat_C1__x"]["pooled_auroc"], pt["flat__p"]["pooled_auroc"],
                 pt["core_5x64_C1__x"]["pooled_auroc"], pt["core_5x64__p"]["pooled_auroc"],
                 pt["core_1x320__p"]["pooled_auroc"], pt["layers_all__p"]["pooled_auroc"],
                 diag["outside"]["pooled"], time.time() - t0), flush=True)

    arms = tuple(points[0])
    # the same-tuning pairs: __p arms for the pooled score, __w arms for the within-question score
    variants = sorted({a.rsplit("__", 1)[0] for a in arms if a.endswith("__p")})
    pairs = [("flat__p", v + "__p") for v in variants if v != "flat"] + \
            [("flat__w", v + "__w") for v in variants if v != "flat"] + \
            [("flat_C1__x", "core_5x64_C1__x"),
             ("core_1x320__p", "sliced_5x64__p"), ("layers_all__p", "layers_5__p"),
             ("core_5x64_none__p", "core_5x64__p"), ("core_5x64_whiten__p", "core_5x64__p")]
    summary = s92.summarize(points, boots, arms, pairs)
    dst = os.path.join(out_dir, "tucker_gap_%s_%s.json" % (model_folder, dataset))
    m["s61"]._write_result(dst, {
        "dataset": dataset, "model_folder": model_folder, "condition": CONDITION,
        "protocol": "question-level split (paper protocol), 5 seeds; readers tuned on 3 inner folds of training questions",
        "grid": [float(v) for v in m["s93"].C_GRID], "n_boot": N_BOOT, "summary": summary,
        "per_seed": per_seed, "diagnostics": diags, "complete": True,
        "elapsed_seconds": round(time.time() - t0, 1)})
    weak = sorted({k for s in per_seed for k, v in s["chosen"].items() if isinstance(v, dict)
                   and "weak_end" in (v.get("edge_within"), v.get("edge_pooled"))})
    limit = sorted({k for s in per_seed for k, v in s["chosen"].items() if isinstance(v, dict)
                    and "limit_end" in (v.get("edge_within"), v.get("edge_pooled"))})
    print("  readers that chose the least regularised value on the grid (the best may lie beyond it): %s" % (weak or "none"))
    print("  readers that chose the no-fitting limit in some seed: %s" % (limit or "none"), flush=True)


# ---------------------------------------------------------------------------------------------
# the rules, applied over the finished cells
# ---------------------------------------------------------------------------------------------

def load_cells(out_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(out_dir, "tucker_gap_*.json"))):
        d = json.load(open(p))
        if d.get("complete"):
            out.append(d)
    return out


def diff(d, a, b, key):
    e = d["summary"]["pairs"]["%s_minus_%s" % (a, b)][key]
    return e["difference"], e["interval"]


def apply_rules(cells):
    """The five rules of the docstring. Returns a list of (rule, holds, text)."""
    n = len(cells)
    need = 3
    lines = []
    rec = []
    r2 = r3 = r4 = r5 = 0
    for d in cells:
        a = {k: v["pooled_mean"] for k, v in d["summary"]["arms"].items()}
        gap0 = a["flat_C1__x"] - a["core_5x64_C1__x"]
        gapT = a["flat__p"] - a["core_5x64__p"]
        rec.append(1 - gapT / gap0 if gap0 > 0 else float("nan"))
        e = diff(d, "core_1x320__p", "sliced_5x64__p", "pooled")
        r2 += int(e[0] >= 0.010 and e[1][0] > 0)
        e = diff(d, "layers_all__p", "layers_5__p", "pooled")
        r3 += int(e[0] >= 0.010 and e[1][0] > 0)
        best = max(("core_5x64_none", "core_5x64_whiten"),
                   key=lambda v: a["%s__p" % v])
        e = diff(d, best + "__p", "core_5x64__p", "pooled")
        r4 += int(e[0] >= 0.010 and e[1][0] > 0)
        r5 += int(np.mean([x["outside"]["pooled"] for x in d["diagnostics"]]) >= 0.55)
    r1 = sum(v >= 0.5 for v in rec)
    lines.append(("R1 regularisation explains at least half of the gap", r1 >= need,
                  "%d of %d cells (recovered share: %s)" % (r1, n, ", ".join("%.2f" % v for v in rec))))
    lines.append(("R2 hidden directions: 1x320 beats 5x64 at equal width", r2 >= need, "%d of %d cells" % (r2, n)))
    lines.append(("R3 layer rank: every layer pattern beats 5", r3 >= need, "%d of %d cells" % (r3, n)))
    lines.append(("R4 preprocessing: no standardising or whitening beats standardising", r4 >= need,
                  "%d of %d cells" % (r4, n)))
    lines.append(("R5 information outside the Tucker span", r5 >= need, "%d of %d cells" % (r5, n)))
    return lines


def summarize_all(out_dir):
    cells = load_cells(out_dir)
    if not cells:
        raise SystemExit("no complete cells in %s" % out_dir)
    print("  %d complete cells" % len(cells))
    print("\n  POOLED AUROC x 100, tuned readers (selected by inner pooled AUROC), means over 5 seeds")
    for d in cells:
        a = {k: 100 * v["pooled_mean"] for k, v in d["summary"]["arms"].items()}
        e0 = 100 * (d["summary"]["arms"]["flat_C1__x"]["pooled_mean"]
                    - d["summary"]["arms"]["core_5x64_C1__x"]["pooled_mean"])
        print("\n  %s / %s" % (d["model_folder"], d["dataset"]))
        print("    flat %.1f (C=1: %.1f) | core 5x64 %.1f (C=1: %.1f) | gap at C=1 %.1f, tuned %.1f"
              % (a["flat__p"], a["flat_C1__x"], a["core_5x64__p"], a["core_5x64_C1__x"], e0,
                 a["flat__p"] - a["core_5x64__p"]))
        ks = sorted((k[len("layers_"):-len("__p")] for k in a if k.startswith("layers_") and k.endswith("__p")),
                    key=lambda k: 99 if k == "all" else int(k))
        print("    layer patterns kept, 64 hidden directions (%s): " % "/".join(ks) + "  ".join(
            "%.1f" % a["layers_%s__p" % k] for k in ks))
        for lab, x, b in (("1x320 minus 5x64 (same decomposition)", "core_1x320__p", "sliced_5x64__p"),
                          ("all layer patterns minus 5", "layers_all__p", "layers_5__p"),
                          ("no standardising minus standardising", "core_5x64_none__p", "core_5x64__p"),
                          ("whitening minus standardising", "core_5x64_whiten__p", "core_5x64__p")):
            e = diff(d, x, b, "pooled")
            print("    %-38s %+.2f [%+.2f, %+.2f]" % (lab, 100 * e[0], 100 * e[1][0], 100 * e[1][1]))
        e = d["diagnostics"]
        print("    flat weights: layer rank %s; share of squared weight outside the Tucker span %.2f; "
              "inside AUROC %.1f, outside %.1f (pooled)"
              % ({k: round(float(np.mean([x["layer_rank"][k]["layer_rank_of_flat_weights"] for x in e])), 1)
                  for k in e[0]["layer_rank"]},
                 float(np.mean([x["share_of_squared_weight_outside"] for x in e])),
                 100 * float(np.mean([x["inside"]["pooled"] for x in e])),
                 100 * float(np.mean([x["outside"]["pooled"] for x in e]))))
    print("\n  THE RULES (fixed before the run, 4 cells needed for a full reading)")
    for name, holds, text in apply_rules(cells):
        print("    %-66s %s  (%s)" % (name, "HOLDS" if holds else "does not hold", text))


# ---------------------------------------------------------------------------------------------
# self-test: end to end on fake data, plus the checks the decomposition slicing needs
# ---------------------------------------------------------------------------------------------

def fake_dataset(tmp, model_folder, dataset, n_q=60, K=10, F=24, seed=0):
    """A small npz in 42's format: label signal on the layer/feature pattern of the core block."""
    rng = np.random.default_rng(seed)
    N = n_q * K
    pid = np.repeat(np.arange(n_q), K)
    hard = rng.uniform(0, 1, n_q)
    y = (rng.uniform(size=N) < 0.1 + 0.7 * hard[pid]).astype(int)
    static_max = rng.standard_normal((N, 9, F))
    static_max[:, 4, 3] += 1.0 * y
    static_max[:, :, 0] += 2.0 * hard[pid][:, None]
    arr = {"static_max": static_max.astype(np.float16),
           "static_q95": rng.standard_normal((N, 9, F)).astype(np.float16),
           "static_q05": rng.standard_normal((N, 9, F)).astype(np.float16),
           "velocity_q95": rng.standard_normal((N, 8, F)).astype(np.float16),
           "velocity_q05": rng.standard_normal((N, 8, F)).astype(np.float16),
           "label": y, "prompt_id": pid}
    d = os.path.join(tmp, model_folder)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "%s_phase2_features.npz" % dataset), **arr)
    return y, pid


def self_test():
    import tempfile
    m = mods()
    s43, s61, s93 = m["s43"], m["s61"], m["s93"]
    rng = np.random.default_rng(0)

    # 1. the slicing is exactly the reported core when nothing is truncated differently: same features as
    #    61's hosvd (same scaling, same U_L; U_D is a randomised SVD, compare through the subspace it spans)
    # a real decomposition needs a clear spectrum: eight strong hidden directions plus small noise
    V = np.linalg.qr(rng.standard_normal((40, 8)))[0] * np.linspace(6, 2, 8)
    X_raw = (rng.standard_normal((300, 9, 8)) @ V.T + 0.05 * rng.standard_normal((300, 9, 40))).astype(np.float32)
    tr = np.arange(200)
    Xs, C = block_cores(X_raw, tr, 5, 12)
    G, U_L, U_D = C[False]
    assert G.shape == (300, 9, 12)
    sliced = slice_core(G, 5, 8)
    ref = s43.fold_pure_core_randomized(X_raw, tr, 5, 8, 5)
    assert sliced.shape == ref.shape == (300, 40)
    # compare the best linear map between them: equal row spaces up to rotation within the hidden factor
    coef, *_ = np.linalg.lstsq(sliced[tr], ref[tr], rcond=None)
    r2 = 1 - ((sliced[tr] @ coef - ref[tr]) ** 2).sum() / ((ref[tr] - ref[tr].mean(0)) ** 2).sum()
    assert r2 > 0.97, r2
    assert np.allclose(slice_core(G, 9, 12), G.reshape(300, -1))
    print("  [PASS] the sliced core spans the same features as 61's reported core (r2 %.3f)" % r2)

    # 2. flat_block is 61's flat PCA, with its basis kept
    sc, mu, comp = flat_block(Xs, tr, 30, 7)
    M = Xs.reshape(len(Xs), -1)
    ref2 = s61.reduce_flat_pca(X_raw, tr, 5, 6, 7)
    assert np.allclose(sc, ref2, atol=1e-3), np.abs(sc - ref2).max()
    assert np.allclose((M - mu) @ comp, sc, atol=1e-4)
    print("  [PASS] flat_block equals 61's flat PCA")

    # 3. whitening gives the training covariance near the identity, and does not use test rows
    Za = rng.standard_normal((500, 20)) @ np.diag(np.linspace(5, 0.5, 20))
    Wa, Wb = whiten(Za, Za[:10])
    cov = np.cov(Wa, rowvar=False)
    assert np.allclose(np.diag(cov), np.diag(cov).mean(), atol=0.25), np.diag(cov)
    assert np.allclose(Wa[:10], Wb)
    print("  [PASS] whitening is fitted on the first argument only")

    # 4. the weights of the flat reader, mapped back, split exactly into the part inside and outside the
    #    Tucker span, and a weight matrix with one layer pattern has layer rank 1
    A = np.outer(rng.standard_normal(9), rng.standard_normal(40))
    assert abs(effective_rank(A) - 1.0) < 1e-6
    assert effective_rank(rng.standard_normal((9, 40))) > 5
    print("  [PASS] the layer rank of a one-pattern weight matrix is 1, and of noise above 5")

    # 5. end to end on a fake cell: every variant, both criteria, intervals, diagnostics, rules, JSON
    tmp = tempfile.mkdtemp()
    mf, ds = "qwen-2.5-7b-instruct", "tydiqa_gp"
    fake_dataset(tmp, mf, ds, n_q=80)
    out = os.path.join(tmp, "out")
    global BLOCKS, SWEEP, N_BOOT
    keep = (BLOCKS, SWEEP, N_BOOT)
    spec_keep = mods()["s44"].CONDITION_SPECS[CONDITION]
    try:
        BLOCKS = (("core", 2, 4, 8), ("static", 2, 4, 8), ("velocity", 2, 4, 8))
        SWEEP = (1, 2, 5, 99)
        N_BOOT = 100
        mods()["s44"].CONDITION_SPECS[CONDITION] = [("core", 2, 4), ("static", 2, 4), ("velocity", 2, 4)]
        s93_grid = s93.C_GRID
        s93.C_GRID = (1e-3, 1e-1, 10.0)
        run_qa(ds, mf, tmp, out)
        s93.C_GRID = s93_grid
        res = json.load(open(os.path.join(out, "tucker_gap_%s_%s.json" % (mf, ds))))
        assert res["complete"] and len(res["per_seed"]) == 5 and len(res["diagnostics"]) == 5
        a = res["summary"]["arms"]
        for need in ("flat__p", "flat__w", "core_5x64__p", "sliced_5x64__p", "core_1x320__p", "layers_all__p", "core_5x64_none__p",
                     "core_5x64_whiten__w", "flat_C1__x", "core_5x64_C1__x", "centred_5x64__p", "centred_1x320__w"):
            assert need in a, need
        assert a["flat__p"]["pooled_mean"] > 0.55
        assert all(d["corr_of_halves_with_flat_reader"] > 0.99 for d in res["diagnostics"]), \
            [d["corr_of_halves_with_flat_reader"] for d in res["diagnostics"]]
        rules = apply_rules([res] * 4)
        assert len(rules) == 5
        summarize_all(out)
    finally:
        BLOCKS, SWEEP, N_BOOT = keep
        mods()["s44"].CONDITION_SPECS[CONDITION] = spec_keep
    print("  [PASS] a fake cell runs end to end: every variant, intervals, diagnostics, rules and JSON")
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--model_folder")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.summarize:
        summarize_all(a.out_dir)
        return
    if not a.dataset or not a.model_folder:
        raise SystemExit("--dataset and --model_folder are required (or --self-test / --summarize)")
    data_dir = a.data_dir
    if not data_dir:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    os.makedirs(a.out_dir, exist_ok=True)
    run_qa(a.dataset, a.model_folder, data_dir, a.out_dir)


if __name__ == "__main__":
    main()
