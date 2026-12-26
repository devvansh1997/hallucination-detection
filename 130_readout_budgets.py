"""Fit matched readouts on cached summaries. See docs/readout_budgets.md."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time
import warnings

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

scar = importlib.import_module("127_package_d_scarcity")
p, depth, inp, s99, require = scar.p, scar.depth, scar.inp, scar.s99, scar.require
SHA = inp.sc.SHA
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OUT = WORK / "results_dec26_readout"
CELLS = ("qy", "qt", "lt", "ly", "ft", "fy")
TASKS = tuple((c, s) for c in CELLS for s in depth.SEEDS)
BUDGETS = (5, 10, 100)
WIDTHS = tuple(a * b for _, a, b in depth.SPEC)
WIDTH = sum(WIDTHS)
K = math.isqrt(WIDTH)
FIXED_C = 1.0
PROJECTION_SEED = 20261226
ARMS = ("tucker_rf", "avg_rf", "rp_rf", "avg_rf_count", "avg_rf_fraction",
        "tucker_lr", "avg_lr", "rp_lr", "tucker_fixed", "avg_fixed", "rp_fixed")
IDENTITY = ("row", "prompt_id", "beam", "label", "key")


def read(path):
    return json.loads(path.read_text())


def path_for(root, cell, seed, budget):
    return root / cell / ("s%d_b%03d.npz" % (seed, budget))


def validate_partition(man, fit, val, test, pool):
    pid, y = man["prompt_id"], man["label"]
    require(np.array_equal(np.sort(np.r_[fit, val]), np.sort(pool)), "pool mismatch")
    ids = [np.unique(pid[rows]) for rows in (fit, val, test)]
    require(not any(np.intersect1d(ids[i], ids[j]).size
                    for i, j in ((0, 1), (0, 2), (1, 2))), "question overlap")
    for rows, qs in zip((fit, val, test), ids):
        require(np.array_equal(rows, np.flatnonzero(np.isin(pid, qs))), "incomplete or reordered beams")
        require(np.unique(y[rows]).size == 2, "single-class partition")
    require(scar.count_mixed_q(y[val], pid[val]) > 0, "no validation pairs")


def partitions(cell, seed, man, full_dir, act_path, prior_dir):
    """Verify the archived rows against the pinned sequences, including duplicate beams."""
    pid, y = man["prompt_id"], man["label"]
    tr, te = depth.split(man, seed)
    prior = prior_dir / cell / ("e14_%s.json" % cell)
    preds = prior.with_name(prior.stem + "_preds.npz")
    sj = read(prior)
    aj = read(act_path)
    ctrl = full_dir / str(seed) / "controls.npz"
    scores = ctrl.with_name("scores.npz")
    sources = {f.name: SHA(f) for f in (prior, preds, act_path, ctrl, scores)}
    require(sj["seq_sha256"] == aj["source_seq_sha"] == man["sha"] and
            sources[preds.name] == sj["preds_sha256"] and
            sources[act_path.name] == sj["act_scarcity_sha256"], "scarcity input changed")
    require(sj["cell"] == aj["cell"] == cell and aj["verified_against_scarcity_json"],
            "scarcity cell provenance")
    plan = {}
    with np.load(ctrl) as cc, np.load(scores) as ac, np.load(preds) as z:
        info = json.loads(str(cc["meta"]))["features"]
        require(info == json.loads(str(ac["meta"]))["stamp"]["features"] and
                info["matched"] == sj["matched_npz_sha256"] and
                info["seq"] == man["sha"] and info["cell"] == cell, "matched inputs differ")
        fit, val = ac["train"], ac["valid"]
        require(np.array_equal(fit, cc["train"]) and np.array_equal(val, cc["valid"]),
                "ACT vs LOTUS fit/validation mismatch")
        validate_partition(man, fit, val, te, tr)
        for col in IDENTITY:
            expected = te if col == "row" else man[col][te]
            require(np.array_equal(expected, ac[col]) and np.array_equal(expected, cc[col]),
                    "ACT identity mismatch: " + col)
        act = ac["risk_within"]
        require(act.shape == (3, len(te)) and np.isfinite(act).all(), "ACT scores")
        plan[100] = (fit, val, cc["matched_all"], act)
        for b in BUDGETS[:-1]:
            frac = b / 100.
            tag = "f%02d_s%d__" % (b, seed)
            r = next(x for x in aj["per_seed"]["%.2f" % frac] if x["seed"] == seed)
            sub, q = scar.scarc.subset_rows(tr, y, pid, seed, cell, frac)
            fit, val, mixed = scar.scarc.split_fit_val(q, sub, y, pid, seed, frac)
            validate_partition(man, fit, val, te, sub)
            require(scar.abl.sha_ints(q) == r["subset_sha16"] and mixed and r["val_has_mixed"]
                    and len(np.unique(pid[fit])) == r["n_fit_questions"]
                    and len(np.unique(pid[val])) == r["n_val_questions"], "scarcity split mismatch")
            for col in IDENTITY + ("fit_rows", "val_rows"):
                if col in ("fit_rows", "val_rows", "row"):
                    expected = {"fit_rows": fit, "val_rows": val, "row": te}[col]
                else:
                    expected = man[col][te]
                require(np.array_equal(expected, z[tag + col]), "scarcity identity mismatch: " + col)
            plan[b] = (fit, val, z[tag + "score"], r["criteria"]["within"])
    require(np.all(np.isin(np.r_[plan[5][0], plan[5][1]], np.r_[plan[10][0], plan[10][1]])),
            "non-nested small budgets")
    return te, plan, info, sources


def project(means, widths=WIDTHS):
    """Independent, label-free orthonormal columns, fixed across all splits and budgets."""
    small = []
    for j, (arr, width) in enumerate(zip(means, widths, strict=True)):
        require(arr.shape[1] >= width, "projection wider than input")
        rng = np.random.default_rng(PROJECTION_SEED + j)
        q, _ = np.linalg.qr(rng.standard_normal((arr.shape[1], width)), mode="reduced")
        small.append(arr @ q.astype(np.float32))
    return np.concatenate(small, axis=1)


def features(raw, fit, seed):
    # Use one train-fitted winsorization/scaling pass per stream for every arm.
    cores, means = [], []
    for j, (name, rl, rd) in enumerate(depth.SPEC):
        x = depth.scaled_stream(raw, name, fit)
        means.append(x.mean(axis=1, dtype=np.float64).astype(np.float32))
        ul, ud = depth.s43.compute_ul_ud_randomized(x[fit], rl, rd, seed + j)
        cores.append(scar.abl.project_chunked(x, ul, ud))
        del x, ul, ud
    tucker = np.concatenate(cores, axis=1)
    avg = np.concatenate(means, axis=1)
    rp = project(means)
    require(tucker.shape == rp.shape == (len(avg), WIDTH), "unexpected feature shape")
    return {"tucker": tucker, "avg": avg, "rp": rp}


def choose_c(curve):
    require(np.isfinite(curve).all(), "bad validation scores")
    return int(np.flatnonzero(curve >= np.max(curve) - 1e-12)[0])


def linear(x, y_fit, y_val, pid_val, fit, val, test, seed, grid=s99.H_GRID):
    """Fit on the fitting IDs only. Select by validation within-AUROC, no refit."""
    require(FIXED_C in grid and list(grid) == sorted(set(grid)), "invalid C grid")
    x = s99.hstd(x, fit)
    xf, xv = x[fit], x[val]
    lr = LogisticRegression(class_weight="balanced", max_iter=s99.LR_MAX_ITER,
                            warm_start=True, random_state=seed)
    curve, params, steps = [], [], []
    for c in grid:
        lr.set_params(C=c)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            lr.fit(xf, y_fit)
        curve.append(s99.within_auroc(lr.decision_function(xv), y_val, pid_val))
        params.append((lr.coef_[0].copy(), float(lr.intercept_[0])))
        steps.append(int(lr.n_iter_[0]))
    best = choose_c(np.asarray(curve))
    fixed = list(grid).index(FIXED_C)
    xt = x[test]
    def predict(i):
        coef, bias = params[i]
        return xt @ coef + bias
    return predict(best), predict(fixed), dict(C=grid[best], validation=curve, iterations=steps)


def detectors(z, fit, val, te, y_fit, y_val, pid_val, seed, trees=200, grid=s99.H_GRID):
    """No test labels in this interface."""
    scores, tuning = {}, {}
    specs = {"tucker_rf": ("tucker", "sqrt"), "avg_rf": ("avg", "sqrt"),
             "rp_rf": ("rp", "sqrt"), "avg_rf_count": ("avg", K),
             "avg_rf_fraction": ("avg", K / WIDTH)}
    candidates = {}
    for key, (rep, mf) in specs.items():
        rf = RandomForestClassifier(n_estimators=trees, class_weight="balanced",
                                    max_features=mf, random_state=seed, n_jobs=-1)
        rf.fit(z[rep][fit], y_fit)
        scores[key] = rf.predict_proba(z[rep][te])[:, 1]
        candidates[key] = int(rf.estimators_[0].max_features_)
    require(candidates["tucker_rf"] == candidates["rp_rf"] == candidates["avg_rf_count"] == K,
            "forest count control mismatch")
    for key, x in z.items():
        scores[key + "_lr"], scores[key + "_fixed"], tuning[key] = linear(
            x, y_fit, y_val, pid_val, fit, val, te, seed, grid)
    require(set(scores) == set(ARMS) and all(a.shape == te.shape and np.isfinite(a).all()
                                            for a in scores.values()), "bad predictions")
    return scores, tuning, candidates


def load_plan(cell, seed, man, check):
    full = (WORK / "results_dec24/raw_preds" if check else scar.MATCHED_ROOTS[cell]) / cell
    act = WORK / ("results_dec25" if check else "dec24-wave/results") / "actvit_scarcity" / (cell + ".json")
    prior = WORK / "results_dec26_mandatory/package_d"
    return partitions(cell, seed, man, full, act, prior)


def run(cell, seeds, out, check=False):
    data = WORK / "data-local" if check else inp.sc.DATA
    man = inp.source(cell, data=data)
    y, pid = man["label"], man["prompt_id"]
    full = scar.MATCHED_ROOTS[cell] / cell
    raw = None
    for seed in seeds:
        te, plans, info, sources = load_plan(cell, seed, man, check)
        print("Verified", cell, seed, [(b, len(plans[b][0])//10, len(plans[b][1])//10)
                                     for b in BUDGETS], "test", len(te)//10, flush=True)
        if check:
            continue
        if raw is None:
            state = read(full / "states.json")
            require(state == info, "different cached state metadata")
            scar.verify_matched_provenance(state, cell, man, full.parent)
            path = full / "matched.npz"
            require(SHA(path) == info["matched"], "matched summary digest mismatch")
            raw = inp.read_features([path], man)
            print("Loaded", path, raw["core"].shape, flush=True)
        for b in BUDGETS:
            dest = path_for(out, cell, seed, b)
            require(not dest.exists(), "already exists: " + str(dest))
            start = time.monotonic()
            fit, val, previous, act_ref = plans[b]
            z = features(raw, fit, seed)
            scores, tuning, candidates = detectors(z, fit, val, te, y[fit], y[val], pid[val], seed)
            widths = {k: a.shape[1] for k, a in z.items()}
            del z
            require(previous.shape == te.shape and np.isfinite(previous).all(), "archive scores")
            scores["archive_rf"] = previous.astype(np.float64)
            corr = float(np.corrcoef(scores["tucker_rf"], previous)[0, 1])
            if b == 100:
                scores["act_risk"] = act_ref
            meta = dict(cell=cell, seed=seed, budget=b, seq=man["sha"], inputs=sources,
                        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        code=SHA(Path(__file__)), job=os.getenv("SLURM_JOB_ID"),
                        numpy=np.__version__, sklearn=sklearn.__version__,
                        matched=info["matched"], widths=widths, candidates=candidates,
                        projection_seed=PROJECTION_SEED, grid=s99.H_GRID, fixed_c=FIXED_C,
                        tuning=tuning, archive_rf_corr=corr, act_aggregate=act_ref if b != 100 else None,
                        n_mixed_validation=scar.count_mixed_q(y[val], pid[val]),
                        seconds=round(time.monotonic()-start, 2),
                        rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))
            inp.sc.save_new(dest, meta=json.dumps(meta, allow_nan=False), row=te,
                            fit=fit, valid=val, **{k: man[k][te] for k in IDENTITY[1:]}, **scores)
            print("Saved", dest, "seconds", meta["seconds"], "RF archive r", corr,
                  "validation choices", {k: v["C"] for k, v in tuning.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-local", action="store_true")
    mode.add_argument("--task", type=int, choices=range(len(TASKS)))
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        if opts.check_local:
            for c in CELLS:
                run(c, depth.SEEDS, opts.out, check=True)
        else:
            c, s = TASKS[opts.task]
            run(c, [s], opts.out)
