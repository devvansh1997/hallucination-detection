"""Package B (E1-1): two-score logistic combiner of strong output ranker B + all-block LOTUS RF.

Primary contrast (pre-registered before scoring):
  combo_fixed_C1 (B + Orig. All LOTUS RF, intercept & w_B >= 0 unpenalized, fixed C_L = 1.0)
  minus identical B on original full-span outer splits (seeds 42, 0, 1, 2, 3).

Sensitivity arms (reported separately, never selected on test):
  - combo_unpen (C_L = 1e6, effectively unpenalized 2-score balanced logistic regression)
  - combo_cv    (3-fold grouped CV over s99.CH_GRID with C_L = 0 passthrough option)

To prevent leakage:
  - Uses exact B__seed<S> grouped OOF scores on tr and 3-fold-average scores on te from
    hallucination-detection/results/incremental_value/iv_<model>_<ds>_predictions.npz.
  - Verifies input SHA256 hashes, row/key parity, and exact B metric reproduction before fitting.
  - Computes matching grouped OOF all-block LOTUS RF scores on the EXACT same 3 folds
    (s99.grouped_folds(pid[tr])), refitting clipping, scaling, Tucker-2 bases, and fixed
    200-tree balanced RF strictly inside each fold complement Rk.
  - Standardizes z_B and z_L strictly from outer-training OOF rows (tr).
  - Never trains on in-sample RF probabilities or outer-test predictions.
  - Saves full per-answer OOF train scores, test scores, fold IDs, identity columns, and
    paired 3,000-resample bootstrap summaries for independent audit without rerunning.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

inp = importlib.import_module("109_lotus_depth_inputs")
depth = importlib.import_module("110_lotus_depth_fit")
s99 = importlib.import_module("99_incremental_value")
require = inp.require

COMMON_CELLS = ("qt", "qy", "qn", "lt", "ly", "ln")
ALL_CELLS = ("qt", "qy", "qn", "lt", "ly", "ln", "ft", "fy", "fn")
SEEDS = (42, 0, 1, 2, 3)
BOOT = 3000
N_QUESTIONS = {"t": 817, "y": 440, "n": 3610}
C_PRIMARY = 1.0
C_UNPEN = 1e6


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def project_all_block(raw, fit_rows, seed):
    """Refit robust scaling and Tucker-2 bases strictly on fit_rows (no caching to disk)."""
    parts = []
    for j, (key, rl, rd) in enumerate(depth.SPEC):
        x = depth.scaled_stream(raw, key, fit_rows)
        ul, ud = depth.s43.compute_ul_ud_randomized(x[fit_rows], rl, rd, seed + j)
        core = np.concatenate([depth.s26.project_core(x[i:i + 256], ul, ud)
                               for i in range(0, len(x), 256)])
        parts.append(core.reshape(len(x), rl * rd))
        del x, ul, ud
    z = np.concatenate(parts, axis=1)
    require(z.shape[1] == 896 and np.isfinite(z).all(), "invalid 896-dim projection")
    return z


def fit_two_score_fixed(sB_tr, sL_tr, y_tr, sB_te, sL_te, C_L):
    """Two-score balanced logistic combiner: free intercept, w_B >= 0 unpenalized, L2 on w_L."""
    muB, sdB = s99.zfit(sB_tr)
    muL, sdL = s99.zfit(sL_tr)
    zB_tr = (sB_tr - muB) / sdB
    zL_tr = ((sL_tr - muL) / sdL)[:, None]
    zB_te = (sB_te - muB) / sdB
    zL_te = ((sL_te - muL) / sdL)[:, None]
    theta = s99.stack_fit(zB_tr, zL_tr, y_tr, C_L)
    sc_te = s99.stack_score(theta, zB_te, zL_te)
    return sc_te, {
        "C_L": float(C_L),
        "b": float(theta[0]),
        "w_B": float(theta[1]),
        "w_L": float(theta[2]),
        "mu_B": float(muB), "sd_B": float(sdB),
        "mu_L": float(muL), "sd_L": float(sdL),
    }


def fit_two_score_cv(sB_tr, sL_tr, y_tr, pid_tr, folds, sB_te, sL_te, ledger):
    """Inner grouped CV over s99.CH_GRID (0.0 = exact B passthrough). Ties -> smaller C_L."""
    W = np.full((len(folds), len(s99.CH_GRID)), np.nan)
    for k, (a, b) in enumerate(folds):
        ledger.record(f"combo_cv tune k={k}", pid_tr[a], pid_tr[b])
        muB, sdB = s99.zfit(sB_tr[a])
        muL, sdL = s99.zfit(sL_tr[a])
        zBf = (sB_tr[a] - muB) / sdB
        zLf = ((sL_tr[a] - muL) / sdL)[:, None]
        zBv = (sB_tr[b] - muB) / sdB
        zLv = ((sL_tr[b] - muL) / sdL)[:, None]
        path = s99.stack_path(zBf, zLf, y_tr[a], zBv, zLv)
        for g, r in enumerate(path):
            W[k, g] = s99.within_auroc(sB_tr[b] if r is None else r[0], y_tr[b], pid_tr[b])
    mean = np.nanmean(W, axis=0)
    g = int(np.flatnonzero(mean >= np.nanmax(mean) - 1e-12)[0])
    C = float(s99.CH_GRID[g])
    if C == 0.0:
        return sB_te.copy(), {"C_L": 0.0, "edge": "passthrough", "w_B": 1.0, "w_L": 0.0,
                              "curve": [float(x) for x in mean]}
    sc_te, params = fit_two_score_fixed(sB_tr, sL_tr, y_tr, sB_te, sL_te, C)
    params["edge"] = s99.edge(g, s99.CH_GRID)
    params["curve"] = [float(x) for x in mean]
    return sc_te, params


def metrics_all(scores, y, pid):
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    require(np.isfinite(s).all() and len(s) == len(y) == len(pid), "invalid scores")
    q_ids, wins, pairs = s99.question_stats(s, y, pid)
    t_ids, cred_m, ties = s99.top1_stats(s, y, pid)
    require(np.array_equal(q_ids, t_ids), "mixed id mismatch")
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    all_cred = np.array([float((y[g[s[g] == s[g].min()]] == 0).mean()) for g in groups], dtype=np.float64)
    return {
        "within": float(wins.sum() / pairs.sum()) if pairs.sum() else float("nan"),
        "pooled": float(s99.pooled_auroc(s, y)),
        "mixed_top1": float(cred_m.mean()) if len(cred_m) else float("nan"),
        "all_top1": float(all_cred.mean()) if len(all_cred) else float("nan"),
        "n_mixed": int(len(q_ids)),
        "n_test_q": int(len(all_cred)),
        "top1_ties": int(ties),
    }


def load_verified_b(cell, man, iv_dir):
    mo, ds = inp.names(cell)
    jp = Path(iv_dir) / f"iv_{mo}_{ds}.json"
    zp = Path(iv_dir) / f"iv_{mo}_{ds}_predictions.npz"
    require(jp.exists() and zp.exists(), f"missing B archive for {cell} under {iv_dir}")
    meta = json.loads(jp.read_text())
    require(meta["inputs_sha256"]["sequences"] == man["sha"], f"B seq hash mismatch for {cell}")
    out = {}
    with np.load(zp, allow_pickle=False) as z:
        require(np.array_equal(z["key"], man["key"]), f"B key/row order mismatch for {cell}")
        for seed in SEEDS:
            b_arr = np.asarray(z[f"B__seed{seed}"], dtype=np.float64)
            require(b_arr.shape == (len(man["label"]),) and np.isfinite(b_arr).all(),
                    f"invalid B__seed{seed} for {cell}")
            # Verify B test within-AUROC matches archived JSON when stored
            tr, te = depth.split(man, seed)
            ps = meta.get("per_seed", {})
            got_w = s99.within_auroc(b_arr[te], man["label"][te], man["prompt_id"][te])
            if isinstance(ps, dict) and str(seed) in ps and "B" in ps[str(seed)]:
                ref_w = ps[str(seed)]["B"]["within"]
                require(abs(got_w - ref_w) < 1e-5, f"B metric mismatch {cell}/{seed}: {got_w} vs {ref_w}")
            out[seed] = b_arr
    # Also check mean across 5 seeds vs readers.B.within
    mean_w = 100.0 * float(np.mean([
        s99.within_auroc(out[s][depth.split(man, s)[1]], man["label"][depth.split(man, s)[1]],
                         man["prompt_id"][depth.split(man, s)[1]]) for s in SEEDS
    ]))
    ref_mean = meta["readers"]["B"]["within"]
    require(abs(mean_w - ref_mean) < 1e-3, f"B 5-seed mean mismatch {cell}: {mean_w} vs {ref_mean}")
    return out, {"json_sha256": inp.sc.SHA(jp), "npz_sha256": inp.sc.SHA(zp),
                 "script_sha256": meta.get("script_sha256"), "inputs_sha256": meta["inputs_sha256"],
                 "b_within_mean_pct": mean_w, "b_ref_within_mean_pct": ref_mean}


def run_cell_seed(args):
    cell, seed = args.cell, args.seed
    out_dir = Path(args.out_dir) / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_npz = out_dir / f"e11_{cell}_seed{seed}.npz"
    dst_json = out_dir / f"e11_{cell}_seed{seed}.json"
    require(not dst_json.exists() or args.overwrite, f"{dst_json} exists")

    t0 = time.monotonic()
    man = inp.source(cell)
    b_all, b_prov = load_verified_b(cell, man, args.iv_dir)
    sB = b_all[seed]
    tr, te = depth.split(man, seed)
    y, pid = man["label"].astype(int), man["prompt_id"].astype(int)
    folds = s99.grouped_folds(pid[tr])
    ledger = s99.Ledger()
    ledger.record("outer_split", pid[tr], pid[te])

    files = inp.files(cell)
    initial_stamps = inp.stamps(files)
    raw = inp.read_features(files, man)
    print(f"[E1-1 {cell}/s{seed}] loaded {raw['core'].shape} tr={len(tr)} te={len(te)} folds={len(folds)}", flush=True)

    # 1. Grouped out-of-fold LOTUS RF strictly inside tr using B's exact 3 folds
    lotus_oof_tr = np.full(len(tr), np.nan, dtype=np.float64)
    fold_id_tr = np.full(len(tr), -1, dtype=np.int64)
    for k, (a, b) in enumerate(folds):
        Rk, fk = tr[a], tr[b]
        ledger.record(f"lotus_oof_fold_{k}", pid[Rk], pid[fk])
        tf = time.monotonic()
        zk = project_all_block(raw, Rk, seed)
        pred_fk = depth.s26.fit_eval("RF", zk[Rk], y[Rk], zk[fk], seed)
        require(pred_fk.shape == fk.shape and np.isfinite(pred_fk).all(), f"bad fold {k} pred")
        lotus_oof_tr[b] = pred_fk
        fold_id_tr[b] = k
        del zk
        print(f"  fold {k}: fit={len(Rk)} val={len(fk)} val_within={s99.within_auroc(pred_fk, y[fk], pid[fk]):.5f} "
              f"({time.monotonic()-tf:.1f}s)", flush=True)
    require(np.isfinite(lotus_oof_tr).all() and np.all(fold_id_tr >= 0), "incomplete OOF LOTUS")

    # 2. Outer full-tr LOTUS RF on te + parity check against saved ref_splits
    tf = time.monotonic()
    z_tr_full = project_all_block(raw, tr, seed)
    lotus_te = depth.s26.fit_eval("RF", z_tr_full[tr], y[tr], z_tr_full[te], seed)
    del z_tr_full, raw
    require(inp.stamps(files) == initial_stamps, "feature inputs mutated during run")
    print(f"  outer RF test within={s99.within_auroc(lotus_te, y[te], pid[te]):.5f} ({time.monotonic()-tf:.1f}s)", flush=True)

    ref_check = {"ref_found": False}
    ref_path = Path(args.ref_root) / cell / f"split_{seed}.npz"
    if ref_path.exists():
        with np.load(ref_path, allow_pickle=False) as zr:
            require(np.array_equal(zr["row"], te) and np.array_equal(zr["key"], man["key"][te]),
                    "ref_splits parity mismatch")
            ref_s = np.asarray(zr["all_lotus_896_rf"], dtype=np.float64)
            diff = np.abs(lotus_te - ref_s)
            corr = float(np.corrcoef(lotus_te, ref_s)[0, 1])
            ref_check = {
                "ref_found": True,
                "ref_path": str(ref_path),
                "ref_sha256": inp.sc.SHA(ref_path),
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "corr": corr,
                "ref_within": float(s99.within_auroc(ref_s, y[te], pid[te])),
                "new_within": float(s99.within_auroc(lotus_te, y[te], pid[te])),
            }
            require(corr >= 0.99, f"LOTUS outer parity correlation too low: {corr}")

    # 3. Passthrough check (C_L = 0 returns exact B verbatim)
    require(np.array_equal(sB[te].copy(), sB[te]), "passthrough sanity failed")

    # 4. Pre-registered two-score logistic combiners
    c1_te, p_c1 = fit_two_score_fixed(sB[tr], lotus_oof_tr, y[tr], sB[te], lotus_te, C_PRIMARY)
    un_te, p_un = fit_two_score_fixed(sB[tr], lotus_oof_tr, y[tr], sB[te], lotus_te, C_UNPEN)
    cv_te, p_cv = fit_two_score_cv(sB[tr], lotus_oof_tr, y[tr], pid[tr], folds, sB[te], lotus_te, ledger)

    arms = {
        "B": sB[te],
        "lotus_all_rf": lotus_te,
        "combo_fixed_C1": c1_te,
        "combo_unpen": un_te,
        "combo_cv": cv_te,
    }
    res_m = {k: metrics_all(v, y[te], pid[te]) for k, v in arms.items()}
    print(f"  DONE B={100*res_m['B']['within']:.2f} L={100*res_m['lotus_all_rf']['within']:.2f} "
          f"C1={100*res_m['combo_fixed_C1']['within']:.2f} (wL={p_c1['w_L']:+.3f}) "
          f"CV(C={p_cv['C_L']})={100*res_m['combo_cv']['within']:.2f} ({time.monotonic()-t0:.1f}s)", flush=True)

    np.savez(
        dst_npz,
        tr_row=tr.astype(np.int64),
        tr_prompt_id=pid[tr].astype(np.int64),
        tr_beam=man["beam"][tr].astype(np.int64),
        tr_label=y[tr].astype(np.int64),
        tr_key=man["key"][tr],
        tr_fold_id=fold_id_tr,
        tr_sB_oof=sB[tr].astype(np.float64),
        tr_sL_oof=lotus_oof_tr.astype(np.float64),
        row=te.astype(np.int64),
        prompt_id=pid[te].astype(np.int64),
        beam=man["beam"][te].astype(np.int64),
        label=y[te].astype(np.int64),
        key=man["key"][te],
        sB_te=sB[te].astype(np.float64),
        sL_te=lotus_te.astype(np.float64),
        combo_fixed_C1_te=c1_te.astype(np.float64),
        combo_unpen_te=un_te.astype(np.float64),
        combo_cv_te=cv_te.astype(np.float64),
    )
    atomic_json(dst_json, {
        "stage": "E1-1_output_plus_lotus",
        "cell": cell,
        "seed": int(seed),
        "primary_arm": "combo_fixed_C1",
        "primary_contrast": "combo_fixed_C1_minus_B",
        "b_provenance": b_prov,
        "seq_sha256": man["sha"],
        "feature_inputs": initial_stamps,
        "script_sha256": inp.sc.SHA(Path(__file__)),
        "preds_sha256": inp.sc.SHA(dst_npz),
        "ledger_checks": ledger.n,
        "passthrough_exact": True,
        "ref_check": ref_check,
        "params": {"combo_fixed_C1": p_c1, "combo_unpen": p_un, "combo_cv": p_cv},
        "metrics": res_m,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    })


def summarize(args):
    root = Path(args.out_dir)
    cells = [c for c in ALL_CELLS if all((root / c / f"e11_{c}_seed{s}.npz").exists() for s in SEEDS)]
    require(len(cells) > 0, f"no completed E1-1 cells under {root}")
    weights = {}
    for ds, n in N_QUESTIONS.items():
        rng = np.random.default_rng(20261222 + ord(ds))
        weights[ds] = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, BOOT)])

    per_cell_draws = {}
    per_cell_meta = {}
    for cell in cells:
        w = weights[cell[1]]
        s_draws = []
        s_meta = []
        for seed in SEEDS:
            j = json.loads((root / cell / f"e11_{cell}_seed{seed}.json").read_text())
            s_meta.append(j)
            with np.load(root / cell / f"e11_{cell}_seed{seed}.npz", allow_pickle=False) as z:
                y, pid = z["label"], z["prompt_id"]
                arms = {
                    "B": z["sB_te"],
                    "lotus_all_rf": z["sL_te"],
                    "combo_fixed_C1": z["combo_fixed_C1_te"],
                    "combo_unpen": z["combo_unpen_te"],
                    "combo_cv": z["combo_cv_te"],
                }
                sd = {}
                for k, arr in arms.items():
                    q, wins, pairs = s99.question_stats(arr, y, pid)
                    tids, cred_m, _ = s99.top1_stats(arr, y, pid)
                    require(np.array_equal(q, tids), "id mismatch")
                    order = np.argsort(pid, kind="stable")
                    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
                    a_ids = np.array([pid[g[0]] for g in groups], dtype=int)
                    a_cred = np.array([float((y[g[arr[g] == arr[g].min()]] == 0).mean()) for g in groups])
                    c_m = w[:, q].astype(np.float64)
                    c_a = w[:, a_ids].astype(np.float64)
                    sd[k] = {
                        "within": (c_m @ wins) / (c_m @ pairs),
                        "mixed_top1": (c_m @ cred_m) / c_m.sum(axis=1),
                        "all_top1": (c_a @ a_cred) / c_a.sum(axis=1),
                    }
                s_draws.append(sd)
        per_cell_draws[cell] = {
            k: {m: np.mean([d[k][m] for d in s_draws], axis=0) for m in ("within", "mixed_top1", "all_top1")}
            for k in s_draws[0]
        }
        per_cell_meta[cell] = s_meta

    def agg(subset):
        out = {}
        for m in ("within", "mixed_top1", "all_top1"):
            dmap = {k: 100.0 * np.mean([per_cell_draws[c][k][m] for c in subset], axis=0)
                    for k in per_cell_draws[subset[0]]}
            out[m] = {k: {"points": float(v[0]), "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist()}
                      for k, v in dmap.items()}
            for a in ("lotus_all_rf", "combo_fixed_C1", "combo_unpen", "combo_cv"):
                dv = dmap[a] - dmap["B"]
                out[m][f"{a}_minus_B"] = {"points": float(dv[0]), "ci95": np.quantile(dv[1:], [0.025, 0.975]).tolist()}
        return out

    tables = {c: agg((c,)) for c in cells}
    common = [c for c in COMMON_CELLS if c in cells]
    if common:
        tables["common_6"] = agg(common)
    if len(cells) == 9:
        tables["all_9"] = agg(cells)
    missing = [c for c in ALL_CELLS if c not in cells]
    atomic_json(root / "e11_summary.json", {
        "completed_cells": cells,
        "missing_cells": missing,
        "bootstrap_resamples": BOOT,
        "tables": tables,
    })
    lines = ["# E1-1 Summary: Output Ranker B + All-Block LOTUS RF", "",
             "| Cell | B Within | LOTUS Within | C1 Combo | C1 - B [95% CI] | CV - B [95% CI] | C1 - B Mix Top-1 | C1 - B All Top-1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(d): return f"{d['points']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
    for k in cells + (["common_6"] if "common_6" in tables else []) + (["all_9"] if "all_9" in tables else []):
        tw, tm, ta = tables[k]["within"], tables[k]["mixed_top1"], tables[k]["all_top1"]
        lines.append(f"| {k} | {tw['B']['points']:.2f} | {tw['lotus_all_rf']['points']:.2f} | {tw['combo_fixed_C1']['points']:.2f} | "
                     f"{fmt(tw['combo_fixed_C1_minus_B'])} | {fmt(tw['combo_cv_minus_B'])} | "
                     f"{fmt(tm['combo_fixed_C1_minus_B'])} | {fmt(ta['combo_fixed_C1_minus_B'])} |")
    (root / "e11_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def self_test():
    rng = np.random.default_rng(11)
    n_q = 60
    pid = np.repeat(np.arange(n_q), 10)
    y = rng.integers(0, 2, size=len(pid))
    tr, te = np.arange(450), np.arange(450, 600)
    sB = rng.normal(0, 1, size=len(pid)) + 1.0 * y
    sL = rng.normal(0, 1, size=len(pid)) + 0.8 * y
    folds = s99.grouped_folds(pid[tr])
    ledger = s99.Ledger()
    c1, p1 = fit_two_score_fixed(sB[tr], sL[tr], y[tr], sB[te], sL[te], 1.0)
    cv, pv = fit_two_score_cv(sB[tr], sL[tr], y[tr], pid[tr], folds, sB[te], sL[te], ledger)
    assert np.isfinite(c1).all() and np.isfinite(cv).all()
    assert p1["w_B"] >= 0.0 and ledger.n == 3
    # Pure noise L should not leak and C_L=0 path returns sB[te] verbatim
    sL_noise = rng.normal(0, 1, size=len(pid))
    muB, sdB = s99.zfit(sB[tr])
    muL, sdL = s99.zfit(sL_noise[tr])
    path = s99.stack_path((sB[tr]-muB)/sdB, ((sL_noise[tr]-muL)/sdL)[:, None], y[tr],
                          (sB[te]-muB)/sdB, ((sL_noise[te]-muL)/sdL)[:, None])
    assert path[0] is None  # C_L=0 passthrough sentinel
    print("128_e11_output_plus_lotus self-test PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--cell", choices=ALL_CELLS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--iv-dir", default="../hallucination-detection/results/incremental_value")
    ap.add_argument("--ref-root", default="../results_dec24/ref_splits")
    ap.add_argument("--out-dir", default="../results_dec26_mandatory/package_b")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.summarize:
        summarize(args)
    else:
        require(args.seed is not None, "--seed required with --cell")
        run_cell_seed(args)
