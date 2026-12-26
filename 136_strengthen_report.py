"""Pair question resamples across models and splits. Audit results before reporting."""
import argparse
import importlib
import json
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

refit = importlib.import_module("134_strengthen_refits")
transfer = importlib.import_module("135_strengthen_transfer")
r = importlib.import_module("131_readout_report")
b = refit.base
require, sc = b.require, b.sc
STAGES = ("common", "fusion", "matched", "original", "blind", "historical")
PAIR = (("aligned", "proxy"), ("aligned", "in_model"), ("proxy", "in_model"),
        ("aligned", "orthogonal"), ("aligned", "sign"), ("aligned", "naive"),
        ("score_map", "aligned"), ("score_map", "proxy"), ("score_map", "in_model"))
STACK = (("B_LOTUS", "B_AVG"), ("B_AVG_LOTUS", "B_AVG"), ("B_AVG_LOTUS", "B_LOTUS"),
         ("B_AVG", "B"), ("B_LOTUS", "B"), ("AVG", "LOTUS"), ("AVG", "B"), ("LOTUS", "B"))


def point_table(scores):
    return {k: dict(zip(r.METRICS, x[:, 0])) for k, x in scores.items()}


def verify_stack(z, m, man, tr, te):
    c, seed = m["cell"], m["seed"]
    expected, prov = b.archived(c, seed, man, tr, te)
    require(all(m["inputs"][k] == v for k, v in prov.items()), "changed source archive")
    b.same(z, b.identity(man, tr, "tr_"))
    pid = man["prompt_id"][tr]
    b.same(z, {"tr_fold": b.fold_ids(pid), "AVG": expected["AVG"]})
    for k, (a, held) in enumerate(b.s99.grouped_folds(pid)):
        sub = z["inner_fold"][k]
        require(np.array_equal(sub[a], b.fold_ids(pid[a])) and (sub[held] == -1).all(),
                "wrong tuning partition")
        par = m["avg_tuning"][k]
        require(par["C"] == b.s99.H_GRID[int(np.argmax(np.mean(par["curves"], axis=0)))], "AVG tuning")
    if c in b.COMMON:
        b.same(z, {"B": expected["sB_te"], "LOTUS": expected["sL_te"], "oof_B": expected["tr_sB_oof"],
                   "oof_LOTUS": expected["tr_sL_oof"]})
        require(np.allclose(z["B_LOTUS"], expected["combo_fixed_C1_te"], rtol=1e-7, atol=1e-7),
                "changed fusion reference")
    else:
        require(sc.SHA(b.fal.OUT / (c+".npz")) == m["inputs"]["falcon"]["features"], "Falcon mismatch")
    raw = {key: z[key] for key in ("B", "LOTUS", "AVG")}
    for name, params in m["params"].items():
        names = ("B", "AVG", "LOTUS") if name == "B_AVG_LOTUS" else ("B", name[2:])
        out = np.full(len(te), params["coef"][0])
        for key, w, stats in zip(names, params["coef"][1:], params["stats"], strict=True):
            mu, sd = b.s99.zfit(z["oof_"+key])
            require(np.allclose([mu, sd], stats), "wrong standardization")
            out += w * ((raw[key]-mu) / sd)
        require(np.allclose(out, z[name], rtol=1e-8, atol=1e-8), "stack replay")
    return {k: z[k] for k in b.SCORES}


def mix_reps(positions, rng):
    """Average metrics per refit. Paired seeds for LOTUS and average forests."""
    n = refit.REPS
    weights = rng.multinomial(n, np.full(n, 1/n), r.BOOT).T / n
    weights = np.column_stack([np.full(n, 1/n), weights])
    out = {}
    for k in ("lotus", "avg_rf"):
        per = np.stack([positions.pop(k+str(j)) for j in range(n)])
        out[k] = per.mean(0)
        out[k+"_joint"] = np.sum(per*weights[:, None, :], axis=0)
    if "act0" in positions:
        out["act"] = np.mean([positions.pop("act"+str(i)) for i in range(3)], axis=0)
    out.update(positions)
    return out


def record(stage, cell, seed, manifests, weights, rng, local):
    protocol = "fusion" if stage == "common" else stage
    path = b.dst(protocol, cell, seed)
    cross = stage in transfer.PROTOCOLS
    tm = manifests[cell[-2:]]
    extra = {}
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        require((cell, seed, tm["sha"]) == (m["cell"], m["seed"], m["seq"]), "run identity")
        module = transfer if cross else b if protocol == "fusion" else refit
        require(m["code"] == sc.SHA(module.__file__), "stale code")
        if cross:
            sm = manifests[cell[0]+cell[-1]]
            a, tr, te = transfer.partition(sm, tm, seed, protocol)
            b.same(z, dict(source_fit=a, calibration=tr, supervised_fit=tr[tm["known"][tm["prompt_id"][tr]]]))
            require(m["protocol"] == protocol and m["source_seq"] == sm["sha"], "cross inputs")
            extra = dict(n_source=len(a)//10, n_calibration=len(tr)//10,
                         n_supervised=len(z["supervised_fit"])//10, r2=m["heldout_r2"])
            if protocol == "historical":
                sn, ds = b.inp.names(cell[0]+cell[-1])
                tn, _ = b.inp.names(cell[1:])
                parent = "results_dec25" if local else "dec24-wave/results"
                f = b.BASE / parent / "cross_model_alllayers" / ("cross_%s_to_%s_%s_RF.json" % (sn, tn, ds))
                old = next(x for x in b.read(f)["per_seed"] if x["seed"] == seed)
                require(old["n_test_answers"] == len(te) and old["source_train_answers"] == len(a),
                        "old split mismatch")
                extra["previous_within"] = {k: 100*old[k]["within_prompt_auroc"] for k in transfer.prior.ROWS}
            scores = {k: z[k] for k in transfer.SCORES}
            pairs = PAIR
        elif protocol == "fusion":
            tr, te = b.depth.split(tm, seed)
            scores = verify_stack(z, m, tm, tr, te)
            pairs = STACK
        else:
            tr, te, _, refs, stamp = refit.inputs(cell, seed, tm, stage, local=True) if local else ref_archive(
                cell, seed, tm, stage)
            b.same(z, dict(fit=tr, **refs))
            require(m["inputs"] == stamp and m["protocol"] == stage and
                    m["seeds"] == refit.rng_plan(cell, seed), "refit identity")
            scores = {"archive": z["archive"]}
            for name in ("lotus", "avg_rf", "act"):
                if name in z:
                    rows = z[name]
                    require(len(rows) == (3 if name == "act" else refit.REPS), "missing refit")
                    scores.update({name+str(i): v for i, v in enumerate(rows)})
            pairs = [("lotus", "avg_rf"), ("lotus_joint", "avg_rf_joint"), ("lotus", "archive")]
            if "act" in z:
                pairs.extend([("lotus", "act"), ("lotus_joint", "act"), ("avg_rf", "act")])
        b.same(z, b.identity(tm, te))
        s = r.draws(scores, tm["label"][te], tm["prompt_id"][te], weights)
    if stage in refit.PROTOCOLS:
        extra["individual"] = point_table(s)
        s = mix_reps(s, rng)
    for a, other in pairs:
        s[a+" - "+other] = s[a]-s[other]
    return s, dict(cell=cell, seed=seed, meta=m, n_fit=len(tr)//10, n_test=len(te)//10,
                   n_mixed=b.scar.count_mixed_q(tm["label"][te], tm["prompt_id"][te]),
                   points=point_table(s), **extra), path


def ref_archive(cell, seed, tm, stage):
    # Check the small prediction inputs. The fit job already verified the tensor digest.
    if stage == "original":
        return refit.inputs(cell, seed, tm, stage)
    root = refit.REGISTRY.get(cell, refit.NQ)
    d = root / cell / str(seed)
    ctrl, act = d / "controls.npz", d / "scores.npz"
    with np.load(ctrl) as cc, np.load(act) as ac:
        tr, te = b.depth.split(tm, seed)
        fit, val = ac["train"], ac["valid"]
        require(np.array_equal(np.sort(np.r_[fit, val]), tr) and
                not np.intersect1d(tm["prompt_id"][fit], tm["prompt_id"][val]).size, "fit split")
        for z in (cc, ac):
            b.same(z, dict(b.identity(tm, te), train=fit, valid=val))
        info = json.loads(str(cc["meta"]))["features"]
        require(info["seq"] == tm["sha"] and info == json.loads(str(ac["meta"]))["stamp"]["features"],
                "ACT archive provenance")
        return fit, te, [], dict(archive=cc["matched_all"], act=ac["risk_within"]), dict(
            ctrl=sc.SHA(ctrl), act=sc.SHA(act), matched=info["matched"])


def aggregate(cell_draws, groups, cross):
    means, extra = {}, {}
    for label, keys in groups.items():
        group = r.average([cell_draws[k] for k in keys])
        means[label] = r.intervals(group)
        if cross:
            extra[label] = {}
            for k in ("aligned - proxy", "aligned - in_model", "proxy - in_model"):
                d = np.array([cell_draws[c][k][0, 0] for c in keys])
                extra[label][k] = dict(mean_absolute=float(np.abs(d).mean()), positive=int((d>0).sum()),
                                       total=len(keys))
    return means, extra


def render(stage, tables, cells, extra):
    lines = ["# LOTUS | "+stage, "", "All metrics are percentages. Contrasts are percentage points.",
             "95% intervals use 3,000 paired question resamples. Outer splits are fixed.",
             "Top-1 splits credit at tied minima. Within uses correct versus incorrect pairs in the same question.",
             ""]
    if stage in transfer.PROTOCOLS:
        lines += ["The proxy reads target answers with the source model. Only the in-model benchmark",
                  "uses target grades to train a classifier. Historical splits use target grades to select",
                  "calibration questions. The blind protocol uses all training questions for calibration.",
                  "The protocols have different test sets.", ""]
    if stage in refit.PROTOCOLS:
        lines += ["Refits average five independent model metrics. Rows marked joint also resample",
                  "paired fit seeds within each split. ACT initialization metrics remain fixed.", ""]
    def fmt(a):
        return "%.2f [%.2f, %.2f]" % (a["points"], *a["ci95"])
    for name, block in tables.items():
        lines += ["## "+name, "", "| Method or contrast | Within | Equal question | Mixed top-1 | All top-1 |",
                  "|---|---:|---:|---:|---:|"]
        for key, metrics in block.items():
            lines.append("| %s | %s |" % (key, " | ".join(fmt(metrics[k]) for k in r.METRICS[:4])))
        if name in extra:
            for key, vals in extra[name].items():
                lines += ["", "%s has mean absolute within gap %.2f across %d settings." %
                          (key, vals["mean_absolute"], vals["total"])]
        lines.append("")
    lines += ["## Within-prompt AUROC by setting", ""]
    k = [a for a in next(iter(cells.values())) if " - " not in a and "_joint" not in a]
    lines.extend(["| Setting | "+" | ".join(k)+" |", "|---|"+"---:|"*len(k)])
    for c, block in cells.items():
        lines.append("| %s | %s |" % (c, " | ".join("%.2f" % block[a]["within"]["points"] for a in k)))
    return "\n".join(lines)+"\n"


def report(stage, dest, local=False):
    cross = stage in transfer.PROTOCOLS
    cells = transfer.PAIRS if cross else b.COMMON if stage == "common" else b.CELLS
    groups = {"all": cells}
    if stage == "fusion":
        groups.update(common=b.COMMON, falcon=b.FALCON)
    for ds in ("t", "y", "n"):
        group = [k for k in cells if k[-1] == ds]
        if group:
            groups[b.inp.DATASETS[ds]] = group
    data = b.BASE / "data-local" if local else sc.DATA
    mans = {c: b.inp.source(c, data=data) for c in (b.CELLS if cross else cells) if not (cross and c[-1]=="n")}
    records, hashes, weights, cell_draws = [], {}, {}, {}
    def track(path):
        hashes[str(path.relative_to(b.OUT))] = sc.SHA(path)
    for cell in cells:
        ds = cell[-1]
        if ds not in weights:
            n = b.inp.SIZES[ds]
            rng = np.random.default_rng(20261222 + ord(ds))
            weights[ds] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), r.BOOT)])
        runs = []
        for seed in b.SEEDS:
            rng = np.random.default_rng([20261226, 136, cells.index(cell), seed])
            scores, row, f = record(stage, cell, seed, mans, weights[ds], rng, local)
            track(f)
            records.append(row)
            runs.append(scores)
        cell_draws[cell] = r.average(runs)
        print("Verified", stage, cell, flush=True)
    require(len({x["meta"]["commit"] for x in records}) == 1 and len(records) == len(cells)*5,
            "mixed commits or incomplete records")
    if stage == "fusion":
        for cell in b.FALCON:
            track(b.fal.OUT / (cell+".npz"))
    tables, gap = aggregate(cell_draws, groups, cross)
    by_cell = {k: r.intervals(v) for k, v in cell_draws.items()}
    summary = dict(stage=stage, bootstrap=r.BOOT, fit_commit=records[0]["meta"]["commit"],
                   report_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sc.ROOT,
                                                          text=True).strip(),
                   groups=groups, tables=tables, absolute_gaps=gap, cells=by_cell)
    dest.mkdir(parents=True, exist_ok=True)
    for name, payload in (("summary", summary), ("splits", records)):
        b.scar.atomic_json(dest/(name+".json"), payload)
    (dest/"summary.md").write_text(render(stage, tables, by_cell, gap))
    lines = ["%s  %s\n" % (v, f) for f, v in sorted(hashes.items())]
    for f in ("summary.json", "splits.json", "summary.md"):
        lines.append("%s  %s\n" % (sc.SHA(dest/f), (dest/f).relative_to(b.OUT)))
    manifest = dest/"SHA256SUMS"
    manifest.write_text("".join(lines))
    subprocess.run(["sha256sum", "--check", "--quiet", str(manifest)], cwd=b.OUT, check=True)
    print("Verified", len(records), "files and reports", dest, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--local", action="store_true")
    args = ap.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        report(args.stage, b.OUT / ("local_reports" if args.local else "reports") / args.stage, args.local)
