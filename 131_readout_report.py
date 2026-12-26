"""Audit and summarize the six-cell, paired budget experiment without fitting models."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

run = importlib.import_module("130_readout_budgets")
require = run.require
BOOT = 3000
METRICS = ("within", "equal_question", "mixed_top1", "all_top1", "first_min_mixed", "first_min_all")
# Coefficients apply within every paired resample, before taking interval endpoints.
CONTRASTS = {
    "tucker_rf_minus_avg_rf": {"tucker_rf": 1, "avg_rf": -1},
    "tucker_lr_minus_avg_lr": {"tucker_lr": 1, "avg_lr": -1},
    "tucker_fixed_minus_avg_fixed": {"tucker_fixed": 1, "avg_fixed": -1},
    "tucker_rf_minus_avg_lr": {"tucker_rf": 1, "avg_lr": -1},
    "tucker_lr_minus_rp_lr": {"tucker_lr": 1, "rp_lr": -1},
    "avg_lr_minus_rp_lr": {"avg_lr": 1, "rp_lr": -1},
    "tucker_rf_minus_rp_rf": {"tucker_rf": 1, "rp_rf": -1},
    "tucker_rf_minus_avg_rf_count": {"tucker_rf": 1, "avg_rf_count": -1},
    "tucker_rf_minus_avg_rf_fraction": {"tucker_rf": 1, "avg_rf_fraction": -1},
    "new_minus_archive": {"tucker_rf": 1, "archive_rf": -1},
    "interaction": {"tucker_rf": 1, "avg_rf": -1, "tucker_lr": -1, "avg_lr": 1},
    "interaction_fixed": {"tucker_rf": 1, "avg_rf": -1, "tucker_fixed": -1, "avg_fixed": 1},
    "interaction_width": {"tucker_rf": 1, "rp_rf": -1, "tucker_lr": -1, "rp_lr": 1},
    "interaction_count": {"tucker_rf": 1, "avg_rf_count": -1, "tucker_lr": -1, "avg_lr": 1},
    "interaction_fraction": {"tucker_rf": 1, "avg_rf_fraction": -1, "tucker_lr": -1, "avg_lr": 1},
}


def draws(scores, y, pid, w):
    """Ten consecutive beams in manifest order. Higher risk means more likely wrong."""
    size = run.inp.sc.BEAMS
    require(y.size == pid.size and y.size % size == 0 and np.isin(y, [0, 1]).all(), "labels")
    qs = pid[::size]
    require(np.unique(qs).size == qs.size and np.array_equal(pid, np.repeat(qs, size)), "group order")
    correct = y.reshape(-1, size) == 0
    mask = (~correct)[:, :, None] & correct[:, None, :]
    pairs = mask.sum((1, 2))
    mix = pairs > 0
    wm, wa = w[:, qs[mix]], w[:, qs]
    denom = wm @ pairs[mix]
    require(np.all(denom > 0), "missing mixed questions")
    by_answer = []
    for s in scores.values():
        require(s.shape == y.shape and np.isfinite(s).all(), "bad score vector")
        x = s.reshape(-1, size)
        d = x[:, :, None] - x[:, None, :]
        wins = (((d > 0) + .5 * (d == 0)) * mask).sum((1, 2))
        tied = x == x.min(1, keepdims=True)
        credit = (tied & correct).sum(1) / tied.sum(1)
        first = correct[np.arange(len(qs)), x.argmin(1)]
        by_answer.append([wins, credit, first])
    wins, credit, first = np.asarray(by_answer).transpose(1, 2, 0)
    wm_norm = wm / wm.sum(1, keepdims=True)
    wa_norm = wa / wa.sum(1, keepdims=True)
    values = 100 * np.stack([(wm @ wins[mix]) / denom[:, None],
                             wm_norm @ (wins[mix] / pairs[mix, None]),
                             wm_norm @ credit[mix], wa_norm @ credit,
                             wm_norm @ first[mix], wa_norm @ first], axis=0)
    return {k: values[:, :, i] for i, k in enumerate(scores)}


def audit(path, man, plan, spec, te, w, sources, identity):
    fit, val, archive, act = plan
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        require((meta["cell"], meta["seed"], meta["budget"]) == spec, "wrong task")
        require(meta["inputs"] == sources and meta["seq"] == man["sha"] and
                meta["matched"] == identity["matched"] and meta["code"] == run.SHA(run.__file__),
                "provenance mismatch")
        for k in run.IDENTITY[1:]:
            require(np.array_equal(z[k], man[k][te]), "test manifest mismatch: " + k)
        for k, expected in (("fit", fit), ("valid", val), ("row", te), ("archive_rf", archive)):
            require(np.array_equal(z[k], expected), "replay mismatch: " + k)
        for par in meta["tuning"].values():
            require(par["C"] == meta["grid"][run.choose_c(np.array(par["validation"]))],
                    "C selection mismatch")
        scores = {k: z[k] for k in run.ARMS + ("archive_rf",)}
        if spec[2] == 100:
            require(np.array_equal(z["act_risk"], act), "changed full ACT scores")
            scores.update({"init%d" % i: s for i, s in enumerate(act)})
        else:
            require(meta["act_aggregate"] == act, "changed scarce ACT reference")
        sd = draws(scores, z["label"], z["prompt_id"], w)
    if spec[2] == 100:
        sd["act"] = np.mean([sd.pop("init%d" % i) for i in range(3)], axis=0)
        ref = sd["act"][[0, 4, 5], 0]
    else:
        ref = 100 * np.array([act[k + "_mean"] for k in
                              ("within_prompt_auroc", "first_choice_mixed", "first_choice_all")])
    sd.update({k: sum(v * sd[key] for key, v in terms.items()) for k, terms in CONTRASTS.items()})
    rec = dict(meta=meta, file=path.name, n_fit=len(fit)//10, n_val=len(val)//10,
               n_test=len(te)//10, n_mixed=run.scar.count_mixed_q(man["label"][te], man["prompt_id"][te]),
               points={k: dict(zip(METRICS, a[:, 0])) for k, a in sd.items()},
               act_reference=dict(zip(("within", "first_min_mixed", "first_min_all"), ref)))
    return sd, rec


def average(items):
    require(len(items) and all(a.keys() == items[0].keys() for a in items), "incomplete group")
    return {k: np.mean([a[k] for a in items], axis=0) for k in items[0]}


def intervals(block):
    out = {}
    for k, a in block.items():
        out[k] = {m: dict(points=x[0], ci95=np.quantile(x[1:], [.025, .975]).tolist())
                  for m, x in zip(METRICS, a)}
    return out


def report(root, local=False):
    cells, records, hashes, weights = {}, [], {}, {}
    for c in run.CELLS:
        ds = c[1]
        if ds not in weights:
            n = run.inp.SIZES[ds]
            rng = np.random.default_rng(20261222 + ord(ds))
            weights[ds] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), BOOT)])
        man = run.inp.source(c, data=run.WORK / "data-local" if local else run.inp.sc.DATA)
        splits = {b: [] for b in run.BUDGETS}
        for s in run.depth.SEEDS:
            te, plans, info, sources = run.load_plan(c, s, man, local)
            for b in run.BUDGETS:
                path = run.path_for(root, c, s, b)
                hashes[str(path.relative_to(root))] = run.SHA(path)
                sd, rec = audit(path, man, plans[b], (c, s, b), te, weights[ds], sources, info)
                splits[b].append(sd)
                records.append(rec)
        cells[c] = {b: average(items) for b, items in splits.items()}
    require(len(records) == 90 and len({r["meta"]["commit"] for r in records}) == 1,
            "missing runs or mixed commits")
    cells["mean"] = {b: average([cells[c][b] for c in run.CELLS]) for b in run.BUDGETS}
    table, changes = {}, {}
    for c, results in cells.items():
        table[c] = {b: intervals(val) for b, val in results.items()}
        changes[c] = {b: intervals({k: results[b][k] - results[100][k] for k in CONTRASTS})
                      for b in (5, 10)}
    summary = dict(bootstrap=BOOT, commit=records[0]["meta"]["commit"], cells=table,
                   scarce_minus_full=changes, report_sha=run.SHA(__file__))
    lines = ["# Matched readouts and label budgets", "",
             "Six model/dataset settings, five splits. Scores are percentages.",
             "The intervals use 3,000 paired question resamples conditional on fitted detectors.",
             "ACT scarcity scores are archived initialization means. No paired ACT scarcity intervals.",
             "Main top-1 splits tied minima. Compare ACT across budgets with the first-minimum columns.",
             "", "| Budget | Method | Within | Equal question | Mixed top-1 | All top-1 | First mixed | First all |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for b in run.BUDGETS:
        for k in run.ARMS + ("archive_rf",):
            a = cells["mean"][b][k]
            lines.append("| %d%% | %s | %s |" % (b, k, " | ".join("%.2f" % v for v in a[:, 0])))
        ar = [r["act_reference"] for r in records if r["meta"]["budget"] == b]
        am = {k: np.mean([a[k] for a in ar]) for k in ar[0]}
        summary.setdefault("act_descriptive", {})[b] = am
        lines.append("| %d%% | ACT within | %.2f | - | - | - | %.2f | %.2f |" %
                     (b, am["within"], am["first_min_mixed"], am["first_min_all"]))
    def fmt(m):
        return "%+.2f [%+.2f, %+.2f]" % (m["points"], *m["ci95"])
    lines += ["", "## Paired contrasts in within-prompt AUROC points", "",
              "Interaction = (Tucker - average) with RF minus (Tucker - average) with LR.",
              "", "| Contrast | 5% | 10% | 100% |", "|---|---:|---:|---:|"]
    for k in CONTRASTS:
        lines.append("| %s | %s |" % (k, " | ".join(fmt(table["mean"][b][k]["within"])
                                                     for b in run.BUDGETS)))
    lines += ["", "## Per-setting within-prompt AUROC", "",
              "| Setting | Budget | Tucker RF | Average RF | Tucker LR | Average LR | Interaction |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in run.CELLS:
        for b in run.BUDGETS:
            t = table[c][b]
            cols = ["%.2f" % t[k]["within"]["points"] for k in
                    ("tucker_rf", "avg_rf", "tucker_lr", "avg_lr")]
            lines.append("| %s | %d%% | %s | %s |" % (c, b, " | ".join(cols), fmt(t["interaction"]["within"])))
    run.p.save_json(root / "summary.json", summary)
    run.p.save_json(root / "splits.json", records)
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    for name in ("summary.json", "splits.json", "summary.md"):
        hashes[name] = run.SHA(root / name)
    done = root / "SHA256SUMS"
    tmp = done.with_suffix(".tmp")
    tmp.write_text("".join("%s  %s\n" % (v, k) for k, v in sorted(hashes.items())))
    tmp.replace(done)
    print("Verified", len(records), "records. Reports and checksums at", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", type=Path, default=run.OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        report(args.out, args.local)
