"""Paired nine-block and all-block LOTUS vs PCA on one frozen cell and split."""
import argparse
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

inp = importlib.import_module("109_lotus_depth_inputs")
s61 = importlib.import_module("61_flatten_control")
s99 = importlib.import_module("99_incremental_value")
s43 = s61.mods()["s43"]
s26 = s61.mods()["s26"]
require = inp.require
SPEC = s61.mods()["s44"].CONDITION_SPECS["triple_concat"]
SEEDS = tuple(s43.HARP_SEEDS)
RANKS = (16, 32, 64)
DEPTHS = ("window", "all")
METHODS = ("lotus", "pca")
READERS = ("rf", "lr")
require([tuple(r) for r in SPEC] == [("core", 5, 64), ("static", 5, 64), ("velocity", 4, 64)]
        and SEEDS == (42, 0, 1, 2, 3), "unexpected experiment spec")


def part(cell, seed, out=inp.OUT):
    return out / cell / ("split_%d.npz" % seed)


def split(man, seed):
    pid = man["prompt_id"]
    tr, te = s26.original_harp_split(man["known"], pid, len(pid), seed)
    require(len(tr) + len(te) == len(pid) and not np.intersect1d(pid[tr], pid[te]).size
            and man["known"][pid[tr]].all(), "invalid grouped split")
    return tr, te


def scaled_stream(raw, key, fit):
    """Training-only per-coordinate scaling. One layer at a time limits peak memory."""
    parts = inp.pool.ARRAYS[key]
    n, h, d = raw[parts[0]].shape
    # h includes the embedding (or embedding-to-block-0 difference).
    z = np.empty((n, h-1, d*len(parts)), np.float32)
    for j in range(1, h):
        x = np.concatenate([raw[k][:, j:j+1] for k in parts], axis=2).astype(np.float32)
        z[:, j-1] = s43.robust_scale_3d(x, fit)[:, 0]
    return z


def project(x, fit, rl, rd, seed):
    """Same estimators as 61, sharing scaling and fitting each full basis once."""
    n, h, d = x.shape
    require(min(len(fit)-1, h*d) >= rl*rd and d >= rd and h >= rl, "insufficient PCA or Tucker rank")
    ul, ud = s43.compute_ul_ud_randomized(x[fit], rl, rd, seed)
    core = np.concatenate([s26.project_core(x[i:i+256], ul, ud)
                           for i in range(0, n, 256)]).reshape(n, rl, rd)
    flat = x.reshape(n, h*d)
    mu, pc = s61._fit_pca(flat[fit], rl*rd, seed)
    pca = np.concatenate([(flat[i:i+256] - mu) @ pc for i in range(0, n, 256)])
    return core, pca


def bases(raw, fit, seed, ranks=RANKS, log=print):
    t0 = time.monotonic()
    z = {(depth, method, rank): [] for depth in DEPTHS for method in METHODS for rank in ranks}
    for j, (key, rl, _) in enumerate(SPEC):
        x = scaled_stream(raw, key, fit)
        for depth in DEPTHS:
            # Original raw indices 16:25 or 16:24. scaled_stream dropped index zero.
            a = x if depth == "all" else np.ascontiguousarray(x[:, 15:24-int(key == "velocity")])
            core, pca = project(a, fit, rl, max(ranks), seed+j)
            for r in ranks:
                z[depth, "lotus", r].append(core[:, :, :r].reshape(len(x), rl*r))
                z[depth, "pca", r].append(pca[:, :rl*r])
            del a
        del x
        log("  %s took %.1fs cumulative" % (key, time.monotonic()-t0))
    values = {k: np.concatenate(v, axis=1) for k, v in z.items()}
    for k, arr in values.items():
        require(arr.shape[1] == 14*k[2] and np.isfinite(arr).all(), "invalid projection")
    return values


def arm(depth, method, rank, reader):
    return "%s_%s_%d_%s" % (depth, method, rank*14, reader)


def expected_arms(ranks=RANKS):
    return [arm(d, m, r, c) for d in DEPTHS for m in METHODS for r in ranks for c in READERS]


def metrics(s, y, pid):
    q, top, _ = s99.top1_stats(s, y, pid)
    require(len(q) and np.isfinite(s).all(), "invalid scores")
    return dict(pooled=float(s99.pooled_auroc(s, y)),
                within=float(s99.within_auroc(s, y, pid)), top1=float(top.mean()))


def fit_split(raw, man, seed, ranks=RANKS, grid=s99.H_GRID, log=print):
    tr, te = split(man, seed)
    y, pid = man["label"], man["prompt_id"]
    folds = s99.grouped_folds(pid[tr])
    ledger = s99.Ledger()
    # Run the outer pass first to leave early diagnostics in the job log.
    parts = {}
    scores, points, params = {}, {}, {}
    for k, (a, b) in [("tr", (tr, te))] + [(i, (tr[f], tr[v])) for i, (f, v) in enumerate(folds)]:
        ledger.record("reduction", pid[a], pid[b])
        log("projecting fold %s, %d training answers" % (k, len(a)))
        parts[k] = bases(raw, a, seed, ranks, log)
        if k == "tr":
            for key, z in parts[k].items():
                name = arm(*key, "rf")
                s = s26.fit_eval("RF", z[tr], y[tr], z[te], seed)
                scores[name] = s
                points[name] = metrics(s, y[te], pid[te])
                log("%s pooled %.5f within %.5f" % (name, points[name]["pooled"], points[name]["within"]))
    # Tiny dense LR fits run more efficiently with a single BLAS worker.
    with threadpool_limits(limits=1, user_api="blas"):
        for key in parts["tr"]:
            name = arm(*key, "lr")
            result = s99.run_h_alone({k: z[key] for k, z in parts.items()}, y, pid,
                                      tr, te, folds, seed, ledger, grid=grid)
            scores[name] = result.pop("s")[te]
            params[name] = result
            points[name] = metrics(scores[name], y[te], pid[te])
            log("%s C=%g pooled %.5f within %.5f" %
                (name, result["C"], points[name]["pooled"], points[name]["within"]))
    require(set(scores) == set(expected_arms(ranks)), "missing arm")
    info = {"metrics": points, "parameters": params, "seed": seed, "fit_checks": ledger.n,
            "train": len(tr), "test": len(te), "blocks": raw["core"].shape[1]-1}
    return dict(scores, row=te, **{k: man[k][te] for k in ("prompt_id", "beam", "key", "label")}), info


def run(cell, seed):
    dst = part(cell, seed)
    require(not dst.exists(), "split already saved")
    t0 = time.monotonic()
    man = inp.source(cell)
    files = inp.files(cell)
    initial = inp.stamps(files)
    print(cell, seed, initial, flush=True)
    raw = inp.read_features(files, man)
    print("loaded", raw["core"].shape, "in", round(time.monotonic()-t0, 1), "s", flush=True)
    out, info = fit_split(raw, man, seed)
    require(initial == inp.stamps(files), "feature files changed")
    info.update(cell=cell, model_dataset=inp.names(cell), sha=man["sha"], inputs=initial,
                commit=os.environ.get("LD_COMMIT"), elapsed=time.monotonic()-t0,
                script_sha=inp.sc.SHA(Path(__file__)))
    inp.sc.save_new(dst, meta=json.dumps(info, allow_nan=False), **out)
    print("saved", dst, "after", info["elapsed"], "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=inp.CELLS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    run(args.cell, args.seed)
