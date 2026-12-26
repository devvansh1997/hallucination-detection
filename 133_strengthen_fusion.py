"""Compare identical fixed stacks of output, averaged logistic and LOTUS scores."""
import argparse
import importlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits

old = importlib.import_module("128_e11_output_plus_lotus")
avg = importlib.import_module("129_e12_notucker_control")
fal = importlib.import_module("132_falcon_evidence")
scar = importlib.import_module("127_package_d_scarcity")
inp, depth, s99, require = old.inp, old.depth, old.s99, old.require
sc = inp.sc
BASE = sc.ROOT.parent
OUT = BASE / "results_dec26_strengthen"
PREV = BASE / "results_dec26_mandatory"
SEEDS = old.SEEDS
COMMON = ("qy", "qt", "ly", "lt", "qn", "ln")
FALCON = ("fy", "ft", "fn")
CELLS = COMMON + FALCON
TASKS = [(c, s) for c in CELLS for s in SEEDS]
KEYS = ("prompt_id", "label", "beam", "key")
IDENTITY = ("row",) + KEYS
SCORES = ("B", "LOTUS", "AVG", "B_LOTUS", "B_AVG", "B_AVG_LOTUS")


def read(path):
    return json.loads(path.read_text())


def identity(man, ids, prefix=""):
    return {prefix+"row": ids, **{prefix+k: man[k][ids] for k in KEYS}}


def same(archive, expected):
    for k, v in expected.items():
        require(np.array_equal(archive[k], v), "identity mismatch: " + k)


def dst(stage, cell, seed):
    return OUT / stage / cell / ("split_%d.npz" % seed)


def publish(path, begin, cell, seed, man, te, meta, **data):
    meta.update(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sc.ROOT, text=True).strip(),
                job=os.environ.get("SLURM_JOB_ID"), cell=cell, seed=seed, seq=man["sha"],
                seconds=round(time.monotonic()-begin, 1),
                peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))
    sc.save_new(path, meta=json.dumps(meta, allow_nan=False), **identity(man, te), **data)
    print("Saved", path, "seconds", meta["seconds"], "peak MiB", meta["peak_mib"], flush=True)


def fold_ids(pid):
    result = np.full(len(pid), -1, dtype=int)
    for k, (a, b) in enumerate(s99.grouped_folds(pid)):
        require(not np.intersect1d(pid[a], pid[b]).size, "fold overlap")
        result[b] = k
    require(np.all(result >= 0), "missing fold")
    return result


def archived(cell, seed, man, tr, te):
    """Pin both the identity and origin of the outer scores and old OOF scores."""
    refs, provenance = {}, {}
    for label, pkg, stem in (("avg", "c", "e12_avg"), ("lotus", "b", "e11")):
        if pkg == "b" and cell in FALCON:
            continue
        f = PREV / ("package_"+pkg) / cell / ("%s_%s_seed%d.npz" % (stem, cell, seed))
        m = read(f.with_suffix(".json"))
        require((m["cell"], m["seed"], m["seq_sha256"]) == (cell, seed, man["sha"]) and
                sc.SHA(f) == m["preds_sha256"], "archive mismatch")
        provenance[label] = m["preds_sha256"]
        with np.load(f) as z:
            same(z, identity(man, te))
            if pkg == "c":
                refs["AVG"] = z["avg_lr"]
                provenance["avg_outer_c"] = m["lr_params"]["C"]
                provenance["inputs"] = m["feature_inputs"]
            else:
                require(m["feature_inputs"] == provenance["inputs"], "different input archives")
                same(z, identity(man, tr, "tr_"))
                same(z, {"tr_fold_id": fold_ids(man["prompt_id"][tr])})
                for k in ("tr_sB_oof", "tr_sL_oof", "sB_te", "sL_te", "combo_fixed_C1_te"):
                    refs[k] = z[k]
    return refs, provenance


def avg_oof(raw_train, y, pid, seed, ledger):
    """Independent nested tuning for each held-out training fold. No outer test data."""
    require(len(y) == len(pid) == len(raw_train["core"]), "expected training rows only")
    out = np.full(len(pid), np.nan)
    sub_ids = np.full((3, len(pid)), -1, dtype=int)
    tuning = []
    for k, (a, b) in enumerate(s99.grouped_folds(pid)):
        ledger.record("AVG outer OOF", pid[a], pid[b])
        sub = s99.grouped_folds(pid[a])
        sub_ids[k, a] = fold_ids(pid[a])
        # Use the original LR grid, inner standardization, and validation objective.
        # Compute one matrix at a time and never fit preprocessing on a scored row.
        curves = []
        for i, j in sub:
            train, valid = a[i], a[j]
            ledger.record("AVG nested", pid[train], np.r_[pid[valid], pid[b]])
            x = s99.hstd(avg.depth_avg_features(raw_train, train), train)
            path = s99.lr_path(x[train], y[train], [x[valid]], s99.H_GRID, seed)
            curves.append([s99.within_auroc(s, y[valid], pid[valid]) for s, in path])
            del x
        require(np.isfinite(curves).all(), "missing mixed validation question")
        g = int(np.argmax(np.mean(curves, axis=0)))
        c = s99.H_GRID[g]
        x = s99.hstd(avg.depth_avg_features(raw_train, a), a)
        out[b] = s99.lr_path(x[a], y[a], [x[b]], [c], seed)[0][0]
        del x
        tuning.append(dict(C=c, curves=curves))
        print("AVG fold", k, "C", c, flush=True)
    require(np.isfinite(out).all(), "missing AVG scores")
    return out, sub_ids, tuning


def falcon_output(cell, man, tr, te, seed, ledger, local=False):
    import torch
    path = fal.OUT / (cell + ".npz")
    folder, ds = inp.names(cell)
    seq = torch.load((BASE / "data-local" if local else sc.DATA) / folder / (ds+"_sequences_v1.pt"),
                     map_location="cpu", weights_only=False)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        require(meta["seq"] == man["sha"] and meta["cell"] == cell and meta["code"] == sc.SHA(fal.__file__)
                and meta["text"] == fal.s98.SCRIPT_SHA256, "Falcon inputs changed")
        fal.check(z, man, ds)
        nll, ans, q = z["nll"], z["a_emb"], z["q_emb"][man["prompt_id"]]
        # Identical to script 99. No hidden features enter the B ranker.
        text = s99.TextInputs([str(t) for t in seq["decoded_text"]], np.hstack([ans, q*ans, np.abs(q-ans)]),
                              np.column_stack([z["evidence"], nll, nll*man["n_tokens"]]),
                              list(z["evidence_names"])+["nll_mean", "nll_total"])
    pid = man["prompt_id"]
    result = s99.crossfit_b(text, man["label"], pid, tr, te, s99.grouped_folds(pid[tr]), seed, ledger)
    return result["sB"], dict(features=sc.SHA(path), tuning=result["info"])


def combine(b, test_b, train, test, y):
    """Fixed C=1 for every additional standardized score. B is unpenalized."""
    def standardize(x, t):
        mean, sd = s99.zfit(x)
        return (x-mean)/sd, (t-mean)/sd, [mean, sd]
    zb, bt, bs = standardize(b, test_b)
    zs = [standardize(x, t) for x, t in zip(train, test, strict=True)]
    h, ht = [np.column_stack([p[j] for p in zs]) for j in (0, 1)]
    theta = s99.stack_fit(zb, h, y, C_H=1.0)
    return s99.stack_score(theta, bt, ht), dict(coef=theta.tolist(), stats=[bs]+[p[2] for p in zs])


def combinations(train, test, y):
    pred, params = dict(test), {}
    for keys in (("LOTUS",), ("AVG",), ("AVG", "LOTUS")):
        name = "B_" + "_".join(keys)
        pred[name], params[name] = combine(train["B"], test["B"], [train[k] for k in keys],
                                           [test[k] for k in keys], y)
    require(set(pred) == set(SCORES) and all(np.isfinite(v).all() for v in pred.values()), "bad stack")
    return pred, params


def run(cell, seed):
    begin = time.monotonic()
    f = dst("fusion", cell, seed)
    require(not f.exists(), "already fitted")
    man = inp.source(cell)
    tr, te = depth.split(man, seed)
    y, pid = man["label"], man["prompt_id"]
    ledger = s99.Ledger()
    ledger.record("outer split", pid[tr], pid[te])
    refs, provenance = archived(cell, seed, man, tr, te)
    print("Verified prior outputs", cell, seed, len(tr), len(te), flush=True)
    if cell in FALCON:
        b, provenance["falcon"] = falcon_output(cell, man, tr, te, seed, ledger)
        refs.update(tr_sB_oof=b[tr], sB_te=b[te])
    files = inp.files(cell)
    require(inp.stamps(files) == provenance["inputs"], "different raw inputs")
    raw = inp.read_features(files, man)
    if cell in FALCON:
        z = old.project_all_block(raw, tr, seed)
        refs["sL_te"] = depth.s26.fit_eval("RF", z[tr], y[tr], z[te], seed)
        ref = scar.p.checked_reference(cell, seed, man)["all"]
        provenance["rf_archive_corr"] = float(np.corrcoef(refs["sL_te"], ref)[0, 1])
        require(provenance["rf_archive_corr"] >= .99, "different LOTUS scores")
        del z
    # Keep only outer training rows for all inner fits, including every subfold.
    for k in raw:
        raw[k] = raw[k][tr]
    if cell in FALCON:
        l = np.full(len(tr), np.nan)
        for a, b in s99.grouped_folds(pid[tr]):
            ledger.record("LOTUS OOF", pid[tr[a]], pid[tr[b]])
            z = old.project_all_block(raw, a, seed)
            l[b] = depth.s26.fit_eval("RF", z[a], y[tr[a]], z[b], seed)
        require(np.isfinite(l).all(), "missing LOTUS OOF")
        refs["tr_sL_oof"] = l
    a, sub, tune = avg_oof(raw, y[tr], pid[tr], seed, ledger)
    train = dict(B=refs["tr_sB_oof"], AVG=a, LOTUS=refs["tr_sL_oof"])
    test = dict(B=refs["sB_te"], AVG=refs["AVG"], LOTUS=refs["sL_te"])
    pred, params = combinations(train, test, y[tr])
    if cell in COMMON:
        require(np.allclose(pred["B_LOTUS"], refs["combo_fixed_C1_te"], rtol=1e-7, atol=1e-7),
                "fixed LOTUS stack does not reproduce")
    publish(f, begin, cell, seed, man, te, dict(inputs=provenance, avg_tuning=tune, params=params,
            checks=ledger.n, code=sc.SHA(__file__)), **identity(man, tr, "tr_"), tr_fold=fold_ids(pid[tr]),
            inner_fold=sub, **{"oof_"+k: v for k, v in train.items()}, **pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=range(len(TASKS)))
    with threadpool_limits(limits=1, user_api="blas"):
        run(*TASKS[parser.parse_args().task])
