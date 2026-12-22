"""Merge complete LOTUS comparisons with paired question-level bootstrap intervals."""
import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np

fit = importlib.import_module("110_lotus_depth_fit")
inp = fit.inp
require = inp.require
METRICS = ("pooled", "within", "top1")
BOOT = 3000


def weights(dataset, size, n_boot=BOOT):
    # Same question weights for both methods, all seeds and all models on a dataset.
    rng = np.random.default_rng(20261221 + list(inp.DATASETS).index(dataset))
    w = rng.multinomial(size, np.full(size, 1.0/size), size=n_boot)
    return np.vstack((np.ones(size, dtype=np.int32), w.astype(np.int32)))


def draws(score, y, pid, w):
    """Row zero has unit weights. Count half-credit for ties at each distinct score."""
    s = np.argsort(score, kind="stable")
    levels = np.r_[0, np.flatnonzero(np.diff(score[s]))+1]
    p = pid[s]
    neg = (y[s] == 0)
    pooled = []
    for i in range(0, len(w), 64):
        counts = w[i:i+64, p]
        good = np.add.reduceat(counts * neg, levels, axis=1, dtype=np.float64)
        bad = np.add.reduceat(counts * ~neg, levels, axis=1, dtype=np.float64)
        denom = bad.sum(1) * good.sum(1)
        pooled.append((bad * (np.cumsum(good, axis=1) - .5*good)).sum(1) / denom)
    q, wins, pairs = fit.s99.question_stats(score, y, pid)
    qt, first, _ = fit.s99.top1_stats(score, y, pid)
    require(np.array_equal(qt, q), "mixed-question mismatch")
    counts = w[:, q].astype(np.float64)
    out = np.array([np.concatenate(pooled), (counts @ wins)/(counts @ pairs),
                    (counts @ first)/counts.sum(1)])
    require(np.isfinite(out).all(), "empty or degenerate bootstrap sample")
    return out


def estimate(x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return {"points": float(100*x[0]), "ci95": [float(100*lo), float(100*hi)]}


def contrasts(cell_draws):
    table = {}
    for r in fit.RANKS:
        for clf in fit.READERS:
            for j, metric in enumerate(METRICS):
                def arm(depth, method):
                    return cell_draws[fit.arm(depth, method, r, clf)][j]
                lw, pw = arm("window", "lotus"), arm("window", "pca")
                la, pa = arm("all", "lotus"), arm("all", "pca")
                values = {"window_lotus": lw, "window_pca": pw, "all_lotus": la, "all_pca": pa,
                          "window_gap": lw-pw, "all_gap": la-pa, "lotus_depth_gain": la-lw,
                          "pca_depth_gain": pa-pw, "interaction": (la-pa)-(lw-pw)}
                table["%d_%s_%s" % (14*r, clf, metric)] = {k: estimate(v) for k, v in values.items()}
    return table


def cell_results(cell, man, w, out=inp.OUT):
    results = {key: np.zeros((len(METRICS), len(w))) for key in fit.expected_arms()}
    first = None
    for seed in fit.SEEDS:
        path = fit.part(cell, seed, out)
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            require(meta["cell"] == cell and meta["seed"] == seed and meta["sha"] == man["sha"]
                    and meta["script_sha"] == inp.sc.SHA(Path(fit.__file__)), "split provenance " + str(path))
            if first is None:
                first = meta
            require(first["inputs"] == meta["inputs"] and first["blocks"] == meta["blocks"],
                    "different feature versions")
            _, te = fit.split(man, seed)
            require(np.array_equal(z["row"], te), "wrong split")
            for k in ("key", "beam", "label", "prompt_id"):
                require(np.array_equal(z[k], man[k][te]), "mismatch: " + k)
            y, p = z["label"], z["prompt_id"]
            for key in results:
                s = z[key]
                require(s.shape == p.shape and np.isfinite(s).all(), "corrupt score")
                values = draws(s, y, p, w)
                require(np.allclose(values[:, 0], [meta["metrics"][key][k] for k in METRICS],
                                    rtol=0., atol=1e-10), "scoring mismatch " + key)
                results[key] += values/len(fit.SEEDS)
        print(cell, seed, "checked", flush=True)
    return results


def publish(path, text):
    temp = path.with_suffix(path.suffix + ".%d.tmp" % os.getpid())
    temp.write_text(text)
    os.replace(temp, path)


def report(nq=False):
    tables, complete, missing = {}, [], {}
    cells = inp.NQ if nq else inp.ORIGINAL
    for cell in cells:
        absent = [s for s in fit.SEEDS if not fit.part(cell, s).exists()]
        if absent:
            missing[cell] = absent
            continue
        man = inp.source(cell)
        w = weights(cell[1], len(man["known"]))
        res = cell_results(cell, man, w)
        tables[cell] = contrasts(res)
        complete.append(res)
    if not missing:
        tables["overall"] = contrasts({k: np.mean([a[k] for a in complete], axis=0) for k in complete[0]})
    result = dict(tables=tables, missing=missing, cells={c: inp.names(c) for c in cells},
                  n_boot=BOOT, primary="896_rf_pooled.interaction", units="percentage points")
    path = inp.OUT / (("nq_" if nq else "") + ("partial" if missing else "summary"))
    publish(path.with_suffix(".json"), json.dumps(result, indent=2, allow_nan=False))
    lines = ["# LOTUS and flattened PCA" + (" on NQ-Open" if nq else ""), "",
             "The main result uses 896 features and the paper's random forest. All scores are in percentage points. "
             "The interaction is the all-block LOTUS minus PCA gap less the window gap. "
             "Intervals are paired 95% question bootstrap intervals conditional on the fitted models.", ""]
    if missing:
        lines.extend(["**Incomplete runs** " + str(missing), ""])
    for section in ("896_rf_pooled", "896_rf_within", "896_lr_pooled", "896_lr_within"):
        lines.extend(["## " + section.replace("_", " "), "",
                      "| Checkpoint and dataset | Window LOTUS | Window PCA | All LOTUS | All PCA | All gap [95%] | Interaction [95%] |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for cell, table in tables.items():
            overall = "NQ-Open three-model average" if nq else "Six-cell average"
            name = overall if cell == "overall" else " / ".join(inp.names(cell))
            numbers = []
            for key in ("window_lotus", "window_pca", "all_lotus", "all_pca", "all_gap", "interaction"):
                item = table[section][key]
                value = "%.2f" % item["points"]
                if key in ("all_gap", "interaction"):
                    value += " [%.2f, %.2f]" % tuple(item["ci95"])
                numbers.append(value)
            lines.append("| " + " | ".join([name] + numbers) + " |")
        lines.append("")
    lines.append("The accompanying JSON includes every rank, metric, method and contrast.")
    publish(path.with_suffix(".md"), "\n".join(lines) + "\n")
    print(path)
    require(not missing, "incomplete comparison " + str(missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nq-open", action="store_true")
    report(nq=parser.parse_args().nq_open)
