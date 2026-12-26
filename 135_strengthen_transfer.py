"""Grade-independent cross-model alignment and a separate replay of the historical split."""
import argparse
import importlib
import json
import time

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

base = importlib.import_module("133_strengthen_fusion")
prior = importlib.import_module("66_cross_model")
inp, sc, depth, require = base.inp, base.sc, base.depth, base.require
PAIRS = [s+t+d for d in "yt" for s in "qlf" for t in "qlf" if s != t]
TASKS = [(pair, seed) for pair in PAIRS for seed in base.SEEDS]
PROTOCOLS = ("blind", "historical")
SCORES = ("aligned", "proxy", "naive", "sign", "orthogonal", "score_map", "in_model")
CROSS = base.BASE / "data-crossread-alllayers"


def blind_partition(source_pid, source_known, target_pid, seed):
    """Bucket by question ID before any screening. This interface accepts no target grades."""
    questions = np.unique(target_pid)
    require(np.array_equal(questions, np.unique(source_pid)) and
            np.array_equal(questions, np.arange(len(questions))), "unpaired questions")
    order = np.random.default_rng(np.random.SeedSequence([20261226, 135, seed])).permutation(questions)
    calibration = order[:3*len(order)//4]
    train = np.flatnonzero(source_known[source_pid] & np.isin(source_pid, calibration))
    pool = np.isin(target_pid, calibration)
    return train, np.flatnonzero(pool), np.flatnonzero(~pool)


def partition(source, target, seed, protocol):
    sp, tp = source["prompt_id"], target["prompt_id"]
    if protocol == "blind":
        a, b, te = blind_partition(sp, source["known"], tp, seed)
    else:
        require(protocol == "historical", "unrecognized split")
        b, te = depth.split(target, seed)
        tr, _ = depth.split(source, seed)
        a = tr[~np.isin(sp[tr], tp[te])]
    require(len(a) and np.all(np.isin(sp[a], tp[b])) and
            not np.intersect1d(tp[b], tp[te]).size and not np.intersect1d(sp[a], tp[te]).size and
            np.array_equal(np.sort(np.r_[b, te]), np.arange(len(tp))), "unpaired split")
    return a, b, te


def ridge_cv(x, y, groups, test):
    """Script 66's grouped R-squared objective, reusing each inner SVD across penalties."""
    alphas = prior.ALPHA_GRID * len(x)
    quality = []
    for tr, va in GroupKFold(5).split(x, groups=groups):
        require(not np.intersect1d(groups[tr], groups[va]).size, "inner overlap")
        mx, sx = x[tr].mean(0), x[tr].std(0) + 1e-8
        my = y[tr].mean(0)
        u, s, vt = np.linalg.svd((x[tr]-mx)/sx, full_matrices=False)
        left, right = ((x[va]-mx)/sx) @ vt.T, u.T @ (y[tr]-my)
        quality.append([prior.r2_vw(y[va], (left * (s/(s*s+a))) @ right + my) for a in alphas])
    curve = np.mean(quality, axis=0)
    require(np.isfinite(curve).all(), "bad alignment CV")
    idx = int(np.argmax(curve))
    fit = prior.ridge_fit(x, y, float(alphas[idx]))
    return prior.ridge_predict(fit, test), dict(alpha=float(alphas[idx]), cv=curve.tolist())


def alternatives(x, y, test):
    """Axis-wise sign/scale matching and centered orthogonal Procrustes, no outcome labels."""
    mx, my = x.mean(0), y.mean(0)
    u, v = x-mx, y-my
    direction = np.where((u*v).sum(0) < 0, -1., 1.)
    sign = (test-mx) * direction * (y.std(0)/np.maximum(x.std(0), 1.e-8)) + my
    left, _, right = np.linalg.svd(u.T @ v, full_matrices=False)
    ortho = (test-mx) @ (left @ right) + my
    return sign, ortho


def transfer(zs, ys, zx, zt, cal, te, pid, seed):
    """Train on source labels. Calibrate on paired reads of the same unlabeled target beams."""
    x, y = zt[cal].astype(np.float64), zx[cal].astype(np.float64)
    test = zt[te].astype(np.float64)
    require(np.unique(ys).size == 2 and not np.intersect1d(pid[cal], pid[te]).size,
            "invalid transfer partition")
    ridge, config = ridge_cv(x, y, pid[cal], test)
    sign, ortho = alternatives(x, y, test)
    # One source forest for all variants. Proxy incurs a source read at test time.
    total = np.vstack([ridge, zx[te], test, sign, ortho, zx[cal]])
    values = depth.s26.fit_eval("RF", zs, ys, total, seed)
    out = dict(zip(SCORES[:5], np.split(values[:5*len(te)], 5), strict=True))
    # Secondary baseline. Predict the scalar source risk directly from the target features.
    teacher = values[5*len(te):, None]
    student, scalar = ridge_cv(x, teacher, pid[cal], test)
    out["score_map"] = student[:, 0]
    return out, dict(ridge=config, scalar=scalar, heldout_r2=prior.r2_vw(zx[te], ridge))


def load_cross(pair, target, ds, source_folder, target_folder):
    path = CROSS / (source_folder+"_reads_"+target_folder) / (ds+"_alllayers.npz")
    info = base.read(path.with_suffix(".json"))
    pre = info["preflight_self_read"]
    require(info["reader"] == source_folder and info["generator"] == target_folder and
            info["dataset"] == ds and info["all_layers"] and
            info["n_answers"] == info["n_generator_answers"] == len(target["prompt_id"]) and
            pre["answers"] > 0 and min(a["corr"] for a in pre["agreement"].values()) >= .98,
            "wrong cross cache " + pair)
    with np.load(path) as z:
        base.same(z, dict(generator_row=np.arange(len(target["prompt_id"])),
                          label=target["label"], prompt_id=target["prompt_id"]))
        raw = {k: z[k] for k in ("core", "q95", "q05", "v95", "v05")}
        for key, v in raw.items():
            require(v.shape == (len(target["prompt_id"]), info["n_layers_plus_embedding"] -
                                 int(key.startswith("v")), info["hidden_size"]) and
                    all(np.isfinite(v[i:i+128]).all() for i in range(0, len(v), 128)),
                    "invalid cross features " + key)
    return raw, path


def run(pair, seed):
    start = time.monotonic()
    source, target = pair[0]+pair[2], pair[1:]
    sm, tm = inp.source(source), inp.source(target)
    sn, ds = inp.names(source)
    tn, _ = inp.names(target)
    plans = {p: partition(sm, tm, seed, p) for p in PROTOCOLS}
    # The pinned extraction checked prompt text across tokenizers. Validate the self caches
    # against the matching reference runs and cross rows against the pinned target manifest.
    sf, tf = inp.files(source), inp.files(target)
    for cell, man, files in ((source, sm, sf), (target, tm, tf)):
        ref = depth.part(cell, seed, base.scar.p.ref_root(cell))
        with np.load(ref) as z:
            m = json.loads(str(z["meta"]))
            require(m["sha"] == man["sha"] and m["inputs"] == inp.stamps(files), "wrong self cache")
    cross, path = load_cross(pair, tm, ds, sn, tn)
    stamps = inp.stamps(sf+tf+[path])
    src = inp.read_features(sf, sm)
    source_cores = {}
    for protocol, (a, cal, te) in plans.items():
        print("Verified", pair, seed, protocol, "S/cal/test questions", len(a)//10, len(cal)//10, len(te)//10)
        # Only the source training rows enter robust scaling and the source projection.
        both = {k: np.concatenate([src[k][a], cross[k]], axis=0) for k in src}
        z = base.old.project_all_block(both, np.arange(len(a)), seed)
        source_cores[protocol] = (z[:len(a)], z[len(a):])
        del both, z
    del src, cross
    tgt = inp.read_features(tf, tm)
    for protocol, (a, cal, te) in plans.items():
        zs, zx = source_cores[protocol]
        zt = base.old.project_all_block(tgt, cal, seed)
        predictions, details = transfer(zs, sm["label"][a], zx, zt, cal, te, tm["prompt_id"], seed)
        # A distinct supervised benchmark is fitted only after transfer predictions are frozen.
        supervised = cal[tm["known"][tm["prompt_id"][cal]]]
        zi = zt if np.array_equal(supervised, cal) else base.old.project_all_block(tgt, supervised, seed)
        predictions["in_model"] = depth.s26.fit_eval("RF", zi[supervised], tm["label"][supervised],
                                                    zi[te], seed)
        require(set(predictions) == set(SCORES) and all(x.shape == te.shape and np.isfinite(x).all()
                                                        for x in predictions.values()), "transfer outputs")
        require(inp.stamps(sf+tf+[path]) == stamps, "changed inputs")
        meta = dict(source_seq=sm["sha"], inputs=stamps, cross_json=sc.SHA(path.with_suffix(".json")),
                    protocol=protocol, code=sc.SHA(__file__), **details)
        base.publish(base.dst(protocol, pair, seed), start, pair, seed, tm, te, meta,
                     source_fit=a, calibration=cal, supervised_fit=supervised, **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=range(len(TASKS)))
    with threadpool_limits(limits=2, user_api="blas"):
        run(*TASKS[parser.parse_args().task])
