"""Randomness audit on the original and matched all-block protocols."""
import argparse
import importlib
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

base = importlib.import_module("133_strengthen_fusion")
inp, depth, sc, require = base.inp, base.depth, base.sc, base.require
REPS = 5
PROTOCOLS = ("matched", "original")
REGISTRY = base.scar.MATCHED_ROOTS
NQ = base.BASE / "actvit-ext-b2/results/actvit_matched"


def inputs(cell, seed, man, protocol, local=False):
    require(protocol in PROTOCOLS, "unknown refit protocol")
    tr, te = depth.split(man, seed)
    sub = base.BASE / "results_dec24"
    if protocol == "original":
        path = depth.part(cell, seed, sub / "ref_splits" if local else base.scar.p.ref_root(cell))
        with np.load(path) as z:
            base.same(z, base.identity(man, te))
            meta = json.loads(str(z["meta"]))
            require(meta["sha"] == man["sha"] and meta["seed"] == seed and meta["cell"] == cell,
                    "original input provenance")
            files = [] if local else inp.files(cell)
            if not local:
                require(inp.stamps(files) == meta["inputs"], "original features changed")
            return tr, te, files, dict(archive=z["all_lotus_896_rf"]), dict(reference=sc.SHA(path))
    root = sub / "raw_preds" if local else REGISTRY.get(cell, NQ).resolve()
    d = root / cell
    ctrl, score = [d / str(seed) / x for x in ("controls.npz", "scores.npz")]
    with np.load(ctrl) as cc, np.load(score) as ac:
        info = json.loads(str(cc["meta"]))["features"]
        require(info == json.loads(str(ac["meta"]))["stamp"]["features"] and
                info["cell"] == cell and info["seq"] == man["sha"], "ACT provenance")
        fit, val = ac["train"], ac["valid"]
        require(np.array_equal(np.sort(np.r_[fit, val]), tr) and
                not np.intersect1d(man["prompt_id"][fit], man["prompt_id"][val]).size, "bad fit subset")
        for z in (cc, ac):
            base.same(z, dict(base.identity(man, te), train=fit, valid=val))
        require(ac["risk_within"].shape == (3, len(te)), "ACT shape")
        files = [d / "matched.npz"]
        if not local:
            require(base.read(d / "states.json") == info, "state changed")
            base.scar.verify_matched_provenance(info, cell, man, root)
            require(sc.SHA(files[0]) == info["matched"], "matched hash")
        return (fit, te, files, dict(archive=cc["matched_all"], act=ac["risk_within"]),
                dict(ctrl=sc.SHA(ctrl), act=sc.SHA(score), matched=info["matched"]))


def rng_plan(cell, split_seed):
    # Share seeds between protocols for paired comparisons, independent of split assignment.
    seeds = np.random.SeedSequence([20261226, base.CELLS.index(cell), split_seed, 134])
    return [[int(x) for x in child.generate_state(2)] for child in seeds.spawn(REPS)]


def refits(raw, fit, te, yfit, seeds):
    """Fixed training set. Share only deterministic transformations across repeats."""
    cores = [[] for _ in seeds]
    means = []
    for j, (key, rl, rd) in enumerate(depth.SPEC):
        x = depth.scaled_stream(raw, key, fit)
        means.append(x.mean(1, dtype=np.float64).astype(np.float32))
        xf = x[fit]
        # No fitted basis goes to disk. Validation rows are never used for fitting.
        for parts, (svd_seed, _) in zip(cores, seeds, strict=True):
            ul, ud = depth.s43.compute_ul_ud_randomized(xf, rl, rd, svd_seed+j)
            parts.append(base.scar.abl.project_chunked(x, ul, ud))
        del x, xf
        print(key, "projected for", len(seeds), "refits", flush=True)
    avg = np.concatenate(means, axis=1)
    outputs = {"lotus": [], "avg_rf": []}
    for parts, (_, seed) in zip(cores, seeds, strict=True):
        z = np.concatenate(parts, axis=1)
        require(z.shape[1] == 896, "wrong core width")
        for name, rep in (("lotus", z), ("avg_rf", avg)):
            outputs[name].append(depth.s26.fit_eval("RF", rep[fit], yfit, rep[te], seed))
    return {k: np.stack(a) for k, a in outputs.items()}


def run(protocol, cell, seed):
    start = time.monotonic()
    f = base.dst(protocol, cell, seed)
    require(not f.exists(), "duplicate refit")
    man = inp.source(cell)
    fit, te, files, refs, stamp = inputs(cell, seed, man, protocol)
    seeds = rng_plan(cell, seed)
    print("Verified", protocol, cell, seed, len(fit), len(te), seeds, flush=True)
    raw = inp.read_features(files, man)
    scores = refits(raw, fit, te, man["label"][fit], seeds)
    require(all(s.shape == (REPS, len(te)) and np.isfinite(s).all() for s in scores.values()), "scores")
    base.publish(f, start, cell, seed, man, te, dict(inputs=stamp, protocol=protocol, seeds=seeds,
                 code=sc.SHA(__file__)), fit=fit, **scores, **refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("task", type=int, choices=range(len(base.TASKS)))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.protocol, *base.TASKS[args.task])
