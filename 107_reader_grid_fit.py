"""Reader grid on Stokes. Fit a shared baseline and three matched readers per question split.

107 --merge uses all 50 new parts and ten completed TruthfulQA pilot parts.
108 releases fits only after publishing the dataset's validation record.
"""
import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

g = importlib.import_module("106_reader_grid")
s, sc, require = g.matched, g.sc, g.require
s99, prev = g.s99, s.prev
Q, L, I, F = g.Q, g.L, g.I, g.F
ARMS = {Q: "qwen", L: "base_matched", I: "instruct_matched"}
COLUMNS = ("baseline", *ARMS.values())
SEEDS = prev.SEEDS
REPLICATION = (g.Y, g.N, g.V)
SHORT = {g.T: "tqa", g.Y: "tydi", g.N: "nq", g.V: "triv"}
INITIAL_SHA = "7ccf939486f1226caa35b2abf85e4bb5d22f7c3eab09bcf8a4ec07547c03a9d8"


def signature():
    return {**g.signature(), Path(__file__).name: sc.SHA(Path(__file__))}


def publish(path, report):
    tmp = path.with_suffix(".%s.tmp" % os.getpid())
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def part(ds, w, seed):
    return g.OUT / ds / "parts" / ("%s_%d.npz" % (w, seed))


def gate(ds):
    return g.OUT / ds / "verified.json"


def approval(ds):
    """Pin the original 35 completed fits to their exact code and dataset receipts."""
    approved = json.loads(gate(ds).read_text())
    initial = {**g.initial_signature(), Path(__file__).name: INITIAL_SHA}
    require(approved["code"] == signature() or (ds != g.V and approved["code"] == initial),
            "incompatible verification record for " + ds)
    return approved


def text_inputs(ev, texts, man, scores, w):
    """Keep the two pilot tokenizers as length controls even for a third-family writer."""
    pid = man["prompt_id"]
    qmap = {int(q): k for k, q in enumerate(ev["q_pid"])}
    q = ev["q_emb"][[qmap[int(p)] for p in pid]]
    a = ev["a_emb"]
    meaning = np.hstack([a, q * a, np.abs(q - a)]).astype(np.float32)
    x = ev["evidence"].astype(np.float64)
    first, second = (L, Q) if w == L else (Q, L)
    by = {r: dict(row, bytes=np.maximum(1, row["bytes"])) for r, row in scores.items()}
    x[:, 1] = np.log1p(by[first]["ntok"].astype(np.float64))
    names = list(ev["evidence_names"])
    # 105 discards the old NLL columns, replaces them with all three sources and adds length controls.
    T = s99.TextInputs(texts, meaning, np.column_stack((x[:, :5], np.zeros((len(pid), 2)))),
                       names[:5] + ["nll_mean", "nll_total"])
    shared = s.common_text(T, pid, {"writer": by[first], "peer": by[second]}, by[I])
    shared.evidence[:, shared.names.index("at_cap")] = man["n_tokens"] == sc.CAP
    return s99.TextInputs(texts, meaning, np.column_stack((shared.evidence, x[:, 5:])), shared.names + names[5:])


def old_arrays(z, order, origin, mode):
    """Take the selected rows and exactly the needed slice of each old array, one at a time."""
    out = {}
    for key, src in zip(g.m.FIELDS, sc.s65.ARRAYS):
        width = g.m.s64.WIDTH - int(key.startswith("v"))
        start = g.m.MATCH if origin == "all" else 0
        if mode == "tail":
            start = g.m.MATCH - g.m.OLD
            width -= start
        out[key] = z[key if origin == "all" else src][order, start:start + width]
    return out


def features(data, ds, w, r, ix, man, meta):
    origin, mode = g.layout(ds, w, r)
    raw = {}
    if origin != "none":
        path = g.old_path(data, ds, w, r)
        require(sc.SHA(path) == meta["source_sha"], "prior features changed: %s" % path)
        with np.load(path) as z:
            order = g.old_rows(z, origin, man, ix, ds)
            raw = old_arrays(z, order, origin, mode)
    if mode != "reuse":
        path = g.large(ds, w, r)
        require(sc.SHA(path) == meta["new_sha"], "new features changed: %s" % path)
        with np.load(path) as z:
            for k in g.ORDER:
                require(np.array_equal(man[k], z[k]), "new feature order differs: " + k)
            for k in g.m.FIELDS:
                raw[k] = np.concatenate((raw[k], z[k]), axis=1) if mode == "tail" else z[k]
    require(all(v.shape[1] == g.m.s64.WIDTH - int(k.startswith("v")) for k, v in raw.items()),
            "incomplete matched window")
    return s.extra_window(raw, 0)


def fit(T, man, provider, seed):
    t0 = time.monotonic()
    pid, y = man["prompt_id"], man["label"]
    tr, te = prev.split(pid, y, seed)
    ledger = s99.Ledger()
    ledger.record("outer", pid[tr], pid[te])
    folds = s99.grouped_folds(pid[tr])
    cb = s99.crossfit_b(T, y, pid, tr, te, folds, seed, ledger)
    pred, info = {"baseline": cb["sB"][te]}, {"baseline": cb["info"]}
    print("baseline done (%.0fs)" % (time.monotonic() - t0), flush=True)
    for reader, arm in ARMS.items():
        for a, b in folds:
            ledger.record(arm, pid[tr[a]], np.r_[pid[tr[b]], pid[te]])
        Z = s.s100.bases(provider(reader), tr, folds)
        gc.collect()
        st = s99.run_stack(Z, cb, y, pid, tr, te, folds, ledger)
        del Z
        pred[arm] = st.pop("s")[te]
        if st["C_H"] == 0:
            require(np.array_equal(pred[arm], pred["baseline"]), "passthrough mismatch")
        info[arm] = st
        print(arm, "done (%.0fs)" % (time.monotonic() - t0), flush=True)
    info["ledger"] = ledger.n
    require(all(np.isfinite(x).all() for x in pred.values()), "nonfinite predictions")
    return te, pred, info


def run(data, ds, w, seed):
    t0 = time.monotonic()
    require(w in g.NEW[ds], "pilot rows are reused")
    dst = part(ds, w, seed)
    require(not dst.exists(), "existing output " + str(dst))
    seq, ix = g.sequences(data, ds, w)
    man = g.manifest(seq)
    scores, meta, hashes = g.verified(ds, w, man)
    approved = json.loads(gate(ds).read_text())
    require(approved["receipts"][w] == hashes and approved["code"] == signature(), "stale verification")
    path = g.evidence_path(data, ds, w)
    require(sc.SHA(path) == meta[Q]["evidence_sha"], "different evidence")
    with s99.mods()["s98"].load_evidence(path, man) as ev:
        T = text_inputs(ev, seq["decoded_text"], man, scores, w)
    del seq
    print(ds, w, seed, len(ix), "answers", flush=True)

    def provider(r):
        return s.s100.provider(features(data, ds, w, r, ix, man, meta[r]))

    te, pred, info = fit(T, man, provider, seed)
    report = {"dataset": ds, "writer": w, "seed": seed, "code": signature(), "receipts": hashes, "info": info,
              "seconds": round(time.monotonic() - t0, 1)}
    sc.save_new(dst, meta=json.dumps(report, allow_nan=False), te=te, **pred, **{k: man[k][te] for k in g.ORDER})
    print("wrote", dst, report["seconds"], flush=True)


def read_part(ds, w, seed, man, hashes):
    approved = approval(ds)
    require(approved["receipts"][w] == hashes, "different reader receipts")
    with np.load(part(ds, w, seed)) as z:
        rep = json.loads(z["meta"].item())
        require((rep["dataset"], rep["writer"], rep["seed"]) == (ds, w, seed) and
                rep["code"] == approved["code"] and rep["receipts"] == hashes, "mixed fit versions")
        _, te = prev.split(man["prompt_id"], man["label"], seed)
        require(np.array_equal(z["te"], te), "different split")
        for k in g.ORDER:
            require(np.array_equal(man[k][te], z[k]), "different test " + k)
        pred = {k: z[k] for k in COLUMNS}
        require(all(x.shape == te.shape and np.isfinite(x).all() for x in pred.values()), "invalid fit")
    return te, pred


def contrasts(d):
    return {**d, "q_minus_i": d["qwen"] - d["instruct_matched"],
            "q_minus_l": d["qwen"] - d["base_matched"],
            "i_minus_l": d["instruct_matched"] - d["base_matched"],
            **{"gain_" + k: d[k] - d["baseline"] for k in ARMS.values()}}


def evaluate(draws, pid, y, pred):
    d, top, rank = {}, {}, {}
    for k in COLUMNS:
        ids, credit, _ = s99.top1_stats(pred[k], y, pid)
        q, wins, pairs = s99.question_stats(pred[k], y, pid)
        require(len(q) > 0 and np.array_equal(q, ids), "no common mixed questions")
        top[k] = 100 * np.r_[credit.mean(), draws.ratio(ids, credit, np.ones_like(credit))]
        rank[k] = 100 * np.r_[wins.sum() / pairs.sum(), draws.ratio(q, wins, pairs)]
        d[k] = credit
    delta = d["qwen"] - d["instruct_matched"]
    info = {"mixed": len(q), "pairs": int(pairs.sum()), "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum())}
    return {"top1": contrasts(top), "within": contrasts(rank)}, info


def describe(row):
    return {metric: {k: prev.interval(v) for k, v in arms.items()} for metric, arms in row.items()}


def aggregate(cells):
    # Keep the familiar TruthfulQA data and self-reader comparisons out of the main estimate.
    per = {ds: prev.average([cells[ds][w] for w in (L, F)]) for ds in REPLICATION}
    primary = prev.average(list(per.values()))
    delta = primary["top1"]["q_minus_i"]
    direction = np.sign([row["top1"]["q_minus_i"][0] for row in per.values()])
    return {"primary": prev.interval(delta), "external": describe(primary),
            "same_direction": bool(np.all(direction == 1) or np.all(direction == -1)),
            "by_dataset": {ds: describe(v) for ds, v in per.items()},
            "without_dataset": {ds: describe(prev.average([v for k, v in per.items() if k != ds]))
                                for ds in REPLICATION},
            "by_writer": {w: describe(prev.average([cells[ds][w] for ds in REPLICATION])) for w in g.WRITERS}}


def pilot_inputs(data):
    prov = sc.PROV if sc.PROV.exists() else sc.ROOT.parent / "cluster_results/provenance_v3"
    _, man, scores, hashes = g.m.inputs(data, prov, sc.OUT)
    _, _, receipts = g.m.verified(g.m.OUT, man, scores, hashes)
    return hashes, receipts


def merge(data):
    hashes, receipts = pilot_inputs(data)
    subsets = ("all", "nonblank")
    values = {k: {} for k in subsets}
    details = {k: {} for k in subsets}
    for ds in g.NEW:
        draws = s99.Draws(np.arange(len(g.sample(ds))), s99.N_BOOT, seed=20261221 + list(g.NEW).index(ds))
        for key in subsets:
            values[key][ds], details[key][ds] = {}, {}
        for w in g.WRITERS:
            man = g.manifest(g.sequences(data, ds, w)[0])
            pilot = w not in g.NEW[ds]
            if not pilot:
                _, _, digests = g.verified(ds, w, man)
            runs = {k: [] for k in subsets}
            splits = {k: {} for k in subsets}
            for seed in SEEDS:
                if pilot:
                    te, pred, _ = s.load_part(w, seed, man, hashes, receipts)
                else:
                    te, pred = read_part(ds, w, seed, man, digests)
                for key in subsets:
                    if key == "nonblank" and not man["blank"][te].any():
                        runs[key].append(runs["all"][-1])
                        splits[key][seed] = splits["all"][seed]
                        continue
                    use = te if key == "all" else te[~man["blank"][te]]
                    keep = slice(None) if key == "all" else ~man["blank"][te]
                    r, counts = evaluate(draws, man["prompt_id"][use], man["label"][use],
                                         {a: pred[a][keep] for a in COLUMNS})
                    runs[key].append(r)
                    splits[key][seed] = {**counts, **{k: {a: float(v[0]) for a, v in x.items()} for k, x in r.items()}}
            for key in subsets:
                avg = prev.average(runs[key])
                values[key][ds][w] = avg
                details[key][ds][w] = {**describe(avg), "splits": splits[key], "reused": pilot,
                                       "answers": len(man["key"]), "blank": int(man["blank"].sum())}
            print(ds, w, details["all"][ds][w]["top1"]["q_minus_i"], flush=True)
    result = {"code": signature(), "grid_fit_code": {ds: approval(ds)["code"] for ds in g.NEW},
              "draws": s99.N_BOOT, "metric": "first choice, Qwen minus LLaMA-Instruct",
              **{k: {"cells": details[k], **aggregate(values[k])} for k in subsets}}
    publish(g.OUT / "summary.json", result)
    print("primary", result["all"]["primary"], "excluding blanks", result["nonblank"]["primary"], flush=True)


def self_test():
    rng = np.random.default_rng(15)
    D = s99.synthetic(90, 0.5, 0.7, 23, n_beam=4, d_h=6)
    pid, y = D["pid"], D["y"]
    n = len(y)
    man = {"prompt_id": pid, "label": y, "n_tokens": np.ones(n)}
    scores = {r: {"ntok": rng.integers(1, 15, n), "bytes": rng.integers(0, 55, n), "eos": np.zeros(n),
                  "nll": rng.random(n), "entropy": rng.random(n)} for r in g.READERS}
    names = s99.mods()["s98"].evidence_names(g.Y)
    ev = {"q_pid": np.arange(90), "q_emb": rng.normal(size=(90, 5)), "a_emb": rng.normal(size=(n, 5)),
          "evidence": rng.normal(size=(n, len(names))), "evidence_names": names}
    T = text_inputs(ev, D["T"].texts, man, scores, F)
    assert np.isfinite(T.evidence).all() and T.names[-1] == names[-1]
    te, pred, _ = fit(T, man, lambda reader: D["H"], 42)
    np.testing.assert_array_equal(pred["qwen"], pred["instruct_matched"])
    raw = {k: rng.normal(size=(8, 12 - int(k.startswith("v")), 5)) for k in g.m.FIELDS}
    z = {a: raw[k][:, :9 - int(k.startswith("v"))] for k, a in zip(g.m.FIELDS, sc.s65.ARRAYS)}
    old = old_arrays(z, np.arange(8), "cross", "tail")
    for k in old:
        np.testing.assert_array_equal(np.concatenate((old[k], raw[k][:, -3:]), axis=1), raw[k][:, 3:])
    pid = np.repeat(np.arange(50), 4)
    y = np.tile([0, 1, 0, 1], 50)
    sim = {"baseline": y * 0, "qwen": y, "instruct_matched": -y, "base_matched": y * 0}
    draws = s99.Draws(pid, 100, 0)
    a, info = evaluate(draws, pid, y, sim)
    b, _ = evaluate(draws, pid, y, {k: -v for k, v in sim.items()})
    assert info["wins"] == 50 and a["top1"]["baseline"][0] == 50
    cells = {ds: {w: b if w == Q or ds == g.T else a for w in g.WRITERS} for ds in g.NEW}
    assert aggregate(cells)["primary"]["lo"] == 100
    cells[g.N][F] = b
    summary = aggregate(cells)
    assert not summary["same_direction"] and np.isclose(summary["primary"]["points"], 200 / 3)
    assert summary["without_dataset"][g.N]["top1"]["q_minus_i"]["points"] == 100
    print("PASS: masks, passage controls, PCA rows, ties, matching, equal weighting and excluded pilot")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--part", type=int, choices=SEEDS)
    op.add_argument("--merge", action="store_true")
    p.add_argument("--writer", choices=g.WRITERS)
    p.add_argument("--dataset", choices=g.NEW)
    p.add_argument("--data-dir", type=Path, default=sc.DATA)
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.merge:
        merge(args.data_dir)
    elif args.writer and args.dataset:
        run(args.data_dir, args.dataset, args.writer, args.part)
    else:
        p.error("choose --writer and --dataset for a part")
