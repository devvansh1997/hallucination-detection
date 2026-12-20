"""Fit the TruthfulQA access pilot on Stokes, then merge the ten held-out parts locally.

See docs/wave3/probability_access.md. This stage reuses 99's nested stack and
100's paired readers. It never concatenates state matrices or caches PCA bases.
"""
import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

s100 = importlib.import_module("100_hidden_state_value")
s99 = s100.s99
sc = importlib.import_module("101_answer_probabilities")
require = sc.require
WRITERS = sc.MODELS
SEEDS = (42, 0, 1, 2, 3)
SOURCES = ("neither", "writer", "peer", "both")
READERS = ("writer", "peer")
ARMS = tuple(p + "_" + h for p in SOURCES for h in ("base", *READERS))
CROSS = sc.ROOT.parent / "data-crossread"


def signature():
    return {**sc.signature(), **{p.name: sc.SHA(p) for p in [
        Path(__file__), Path(s100.__file__), Path(s99.__file__),
        sc.ROOT / "98_text_evidence.py", sc.ROOT / "61_flatten_control.py",
        sc.ROOT / "26_grouped_baseline.py", sc.ROOT / "methods/base.py"]}}


def text_inputs(T, pid, scores, source):
    """Fix block widths, lengths and flags. Only the probability slots vary."""
    require(source in SOURCES and T.names[-2:] == ["nll_mean", "nll_total"], "unexpected input baseline")
    cols = dict(zip(T.names[:-2], T.evidence[:, :-2].T))
    require(set(cols) == {"log_words", "log_tokens", "empty", "sib_rougeL_mean", "sib_agree_frac"},
            "check the shared evidence columns")
    _, group, counts = np.unique(pid, return_inverse=True, return_counts=True)

    def centered(x):
        return x - (np.bincount(group, weights=x) / counts)[group]

    w = scores["writer"]
    cols["log_peer_tokens"] = np.log1p(scores["peer"]["ntok"])
    cols["log_bytes"] = np.log1p(w["bytes"])
    cols["eos"] = w["eos"]
    cols["at_cap"] = (w["ntok"] == sc.CAP).astype(float)
    for name in ("log_words", "log_tokens", "log_peer_tokens", "log_bytes"):
        rel = centered(cols[name])
        cols[name + "_relative"] = rel
        cols[name + "_abs_relative"] = np.abs(rel)
    # Put a single active source in the first slot whichever model supplies it.
    # Even a column permutation can change an iterative optimizer's stopping step.
    for role in (READERS[::-1] if source == "peer" else READERS):
        r = scores[role]
        total = r["nll"] * r["ntok"]
        features = {"nll": r["nll"], "total": total, "per_byte": total / r["bytes"], "entropy": r["entropy"]}
        for name, x in features.items():
            key = role + "_" + name
            cols[key] = x if source in (role, "both") else np.zeros_like(x)
            cols[key + "_relative"] = centered(cols[key])
    return s99.TextInputs(T.texts, T.meaning, np.column_stack(list(cols.values())), list(cols))


def split(pid, y, seed):
    c = s99.canonical()
    D = {"pid": pid, "y": y, "is_known": c["derive_is_known"](y, pid)}
    return s100.split(D, c, seed)


def fit(D, peer, scores, seed, writer=None):
    """The full nested fits for one split. A missing writer is for synthetic tests only."""
    t0 = time.monotonic()
    y, pid = D["y"], D["pid"]
    tr, te = split(pid, y, seed)
    ledger = s99.Ledger()
    ledger.record("outer split", pid[tr], pid[te])
    folds = s99.grouped_folds(pid[tr])
    for a, b in folds:
        ledger.record("PCA", pid[tr[a]], np.r_[pid[tr[b]], pid[te]])
    # The last reference to each multi-GB raw matrix goes away before loading the next.
    Z = {"writer": s100.bases(D.pop("H"), tr, folds)}
    gc.collect()
    print("writer PCA ready (%.0fs)" % (time.monotonic() - t0), flush=True)
    Z["peer"] = s100.bases(peer(), tr, folds)
    gc.collect()
    print("peer PCA ready (%.0fs)" % (time.monotonic() - t0), flush=True)
    info, pred = {}, {}
    if writer:
        old = s99.crossfit_b(D["T"], y, pid, tr, te, folds, seed, ledger)
        old_h = s99.run_stack(Z["writer"], old, y, pid, tr, te, folds, ledger)
        entry = {"S": {"B": old["sB"], "BH_own": old_h["s"]}, "te": te}
        info["replay"] = s100.check_against_99(writer, sc.DS, seed, entry, D["key"])
        print("reproduces 99", info["replay"], flush=True)

    for source in SOURCES:
        T = text_inputs(D["T"], pid, scores, source)
        cb = s99.crossfit_b(T, y, pid, tr, te, folds, seed, ledger)
        pred[source + "_base"] = cb["sB"][te]
        info[source] = {"baseline": cb["info"]}
        for who in READERS:
            stack = s99.run_stack(Z[who], cb, y, pid, tr, te, folds, ledger)
            s = stack.pop("s")[te]
            if stack["C_H"] == 0:
                require(np.array_equal(s, cb["sB"][te]), "passthrough changed baseline scores")
            pred[source + "_" + who] = s
            info[source][who] = stack
        print("%s done (%.0fs)" % (source, time.monotonic() - t0), flush=True)
    info["ledger_checks"] = ledger.n
    require(all(np.isfinite(s).all() for s in pred.values()), "non-finite held-out scores")
    return te, pred, info


def part_path(out, writer, seed):
    return out / "parts" / ("%s_%d.npz" % (writer, seed))


def run_part(args, scores, hashes):
    t0 = time.monotonic()
    writer, seed, ds = args.writer, args.part, sc.DS
    require([hashes[m] for m in WRITERS] == args.scores, "files differ from the verified GPU wave")
    dst = part_path(args.out_dir, writer, seed)
    require(not dst.exists(), "part already exists: %s" % dst)
    other = s100.OTHER[writer]
    cross = CROSS / ("%s_reads_%s" % (other, writer)) / (ds + "_window.npz")
    rep = json.loads(cross.with_suffix(".json").read_text())
    require((rep["reader"], rep["generator"], rep["dataset"]) == (other, writer, ds) and
            rep["hidden_state_indices"] == sc.s65.WINDOW and rep["answer_stats"]["empty"] == 0 and
            rep["n_answers"] == rep["n_generator_answers"] == len(scores["writer"]["key"]) and
            rep["answer_stats"]["eos_appended"] == int(scores["peer"]["eos"].sum()) and
            all(v["corr"] >= sc.s65.CHECK_CORR for v in rep["preflight_self_read"]["agreement"].values()) and
            not any(rep["nonfinite_entries"].values()), "invalid cross-read report")
    D, digests = s99.load_cell(writer, ds, args.data_dir, with_windows=False)
    require(np.array_equal(D["key"], scores["writer"]["key"]), "states and probabilities differ in order")
    digests["cross"] = sc.SHA(cross)
    digests["evidence"] = sc.SHA(args.data_dir / writer / (ds + "_text_evidence.npz"))
    digests["reference"] = sc.SHA(Path(s99.OUT_DIR) / ("iv_%s_%s_predictions.npz" % (writer, ds)))
    print(writer, seed, "loaded in %.0fs" % (time.monotonic() - t0), flush=True)

    def peer():
        return s100.provider(s100.reader_feats(CROSS, other, writer, ds, D["y"], D["pid"]))

    te, pred, info = fit(D, peer, scores, seed, writer)
    meta = {"writer": writer, "seed": seed, "dataset": ds, "code": signature(), "inputs": digests,
            "scores": hashes, "info": info, "elapsed_s": round(time.monotonic() - t0, 1)}
    sc.save_new(dst, meta=json.dumps(meta, allow_nan=False), te=te, key=D["key"][te], pid=D["pid"][te],
                y=D["y"][te], **pred)
    print("wrote", dst, meta["elapsed_s"], "seconds", flush=True)


def load_part(path, writer, seed, man, hashes):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        require((meta["writer"], meta["seed"], meta["dataset"]) == (writer, seed, sc.DS) and
                meta["code"] == signature() and meta["scores"] == hashes, "stale or mixed part: %s" % path)
        require(all(meta["info"]["replay"][k]["corr"] > 0.999 for k in ("B", "BH_own")), "failed replay")
        _, te = split(man["prompt_id"], man["label"], seed)
        require(np.array_equal(z["te"], te), "wrong test split")
        for k, ref in (("key", "key"), ("pid", "prompt_id"), ("y", "label")):
            require(np.array_equal(z[k], man[ref][te]), "wrong test " + k)
        pred = {k: z[k] for k in ARMS}
        require(all(s.shape == te.shape and np.isfinite(s).all() for s in pred.values()), "invalid predictions")
    return te, pred, meta


def contrasts(scores):
    out = dict(scores)
    for p in SOURCES:
        out["gap_" + p] = scores[p + "_writer"] - scores[p + "_peer"]
        for h in READERS:
            out["gain_%s_given_%s" % (h, p)] = scores[p + "_" + h] - scores[p + "_base"]
    out["interaction"] = out["gap_writer"] - out["gap_peer"]
    out["add_peer_probabilities"] = scores["both_base"] - scores["writer_base"]
    return out


def metrics(draws, y, pid, pred):
    """The first value is the observed percentage, followed by the paired resamples."""
    within, top = {}, {}
    for name, s in pred.items():
        q, wins, pairs = s99.question_stats(s, y, pid)
        ids, credit, _ = s99.top1_stats(s, y, pid)
        require(len(q) > 0 and np.array_equal(q, ids), "no common mixed questions")
        within[name] = 100 * np.r_[wins.sum() / pairs.sum(), draws.ratio(q, wins, pairs)]
        top[name] = 100 * np.r_[credit.mean(), draws.ratio(ids, credit, np.ones_like(credit))]
    return {"within": contrasts(within), "top1": contrasts(top)}, len(q), int(pairs.sum())


def average(results):
    return {metric: {k: np.mean([r[metric][k] for r in results], axis=0) for k in results[0][metric]}
            for metric in results[0]}


def interval(x):
    require(np.isfinite(x).all(), "undefined estimate or bootstrap draw")
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {"points": float(x[0]), "lo": float(lo), "hi": float(hi)}


def describe(result):
    stats = {metric: {k: interval(v) for k, v in row.items()} for metric, row in result.items()}
    main = stats["within"]
    x, a, b = main["interaction"], main["gap_writer"], main["gap_peer"]
    if x["lo"] > 1 or x["hi"] < -1:
        decision = "material shift"
    elif x["lo"] > -1 and x["hi"] < 1:
        decision = "inside one point"
    else:
        decision = "unresolved"
    stats["decision"] = decision
    stats["clear_reversal"] = (a["lo"] > 0 > b["hi"] or b["lo"] > 0 > a["hi"])
    return stats


def summarize(parts, manifests, scores, n_boot):
    ids = np.unique(manifests[WRITERS[0]]["prompt_id"])
    draws = s99.Draws(ids, n_boot, seed=0)
    result = {}
    for subset in ("all", "canonical_only"):
        rows, averages, per_seed = {}, [], []
        for w in WRITERS:
            man = manifests[w]
            require(np.array_equal(ids, np.unique(man["prompt_id"])), "question universes differ")
            runs, details = [], {}
            for seed in SEEDS:
                te, pred, _ = parts[w][seed]
                if subset == "canonical_only":
                    keep = scores[w]["writer"]["changed"][te] == 0
                    te, pred = te[keep], {k: v[keep] for k, v in pred.items()}
                r, mixed, pairs = metrics(draws, man["label"][te], man["prompt_id"][te], pred)
                runs.append(r)
                details[seed] = {"answers": len(te), "mixed_questions": mixed, "pairs": pairs,
                                 **{m: {k: float(v[0]) for k, v in d.items()} for m, d in r.items()}}
            averages.append(average(runs))
            per_seed.append(runs)
            rows[w] = {**describe(averages[-1]), "splits": details}
        overall = describe(average(averages))
        overall["interaction_by_seed"] = [float(average(rs)["within"]["interaction"][0])
                                          for rs in zip(*per_seed)]
        x, y = [d["within"]["interaction"][0] for d in averages]
        overall["opposing_direction_estimates"] = bool(x * y < 0)
        result[subset] = {**rows, "equal_writers": overall}
    return result


def merge(out, manifests, scores, hashes):
    parts = {}
    for w in WRITERS:
        parts[w] = {s: load_part(part_path(out, w, s), w, s, manifests[w], hashes) for s in SEEDS}
        ref = parts[w][SEEDS[0]][2]["inputs"]
        require(all(p[2]["inputs"] == ref for p in parts[w].values()), "mixed data versions for " + w)
    report = {"dataset": sc.DS, "scores": hashes, "code": signature(), "paired_draws": s99.N_BOOT,
              "units": "percentage points, percentile 95% intervals conditional on fitted splits",
              "parts": {w: {s: p[2] for s, p in runs.items()} for w, runs in parts.items()},
              **summarize(parts, manifests, scores, s99.N_BOOT)}
    for name, stats in report["all"].items():
        print(name, stats["decision"], "clear reversal:", stats["clear_reversal"])
        for k in ("gap_writer", "gap_peer", "interaction", "gain_writer_given_both", "gain_peer_given_both"):
            def fmt(v):
                return "%+.2f [%+.2f, %+.2f]" % (v["points"], v["lo"], v["hi"])
            print("  %-24s within %s   top1 %s" % (k, fmt(stats["within"][k]), fmt(stats["top1"][k])))
    tmp = out / ("summary.%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "summary.json")
    print("wrote", out / "summary.json")


def self_test():
    # Equal probability sources should give the same ranking across the source switch.
    D = s99.synthetic(80, 0.6, 0.8, 18, n_beam=4, d_h=6)
    pid, y = D["pid"], D["y"]
    n = len(pid)
    rng = np.random.default_rng(42)
    state = rng.normal(size=(n, 6))
    T = D["T"]
    names = ["log_words", "log_tokens", "empty", "sib_rougeL_mean", "sib_agree_frac", "nll_mean", "nll_total"]
    ev = rng.random((n, len(names)))
    D["T"] = s99.TextInputs(T.texts, T.meaning, ev, names)
    row = {"ntok": rng.integers(1, 25, n), "bytes": rng.integers(2, 80, n), "eos": rng.integers(2, size=n),
           "nll": rng.random(n), "entropy": rng.random(n), "changed": np.zeros(n, int)}
    scores = dict.fromkeys(READERS, row)
    blank = text_inputs(D["T"], pid, scores, "neither")
    both = text_inputs(D["T"], pid, scores, "both")
    assert blank.names == both.names and "nll_mean" not in blank.names
    assert not blank.evidence[:, -16:].any() and both.evidence[:, -16:].any()
    assert np.array_equal(blank.evidence[:, :-16], both.evidence[:, :-16])
    ev[:, -2:] = 1e6
    assert np.array_equal(both.evidence, text_inputs(D["T"], pid, scores, "both").evidence)
    te, pred, info = fit(D, lambda: lambda fit_rows: state, scores, 42)
    assert set(pred) == set(ARMS) and info["ledger_checks"] > 60
    for h in ("base", *READERS):
        np.testing.assert_allclose(pred["writer_" + h], pred["peer_" + h], atol=1e-6)
    assert np.array_equal(te, split(pid, y, 42)[1])
    # Four candidates in every question, with known perfect, reversed and tied scores.
    pid = np.repeat(np.arange(40), 4)
    y = np.tile([0, 0, 1, 1], 40)
    pred = {k: np.zeros(len(y)) for k in ARMS}
    pred["writer_writer"] = y
    pred["writer_peer"] = -y
    pred["peer_writer"] = -y
    pred["peer_peer"] = y
    a, b = WRITERS
    man = {"prompt_id": pid, "label": y}
    row = {"changed": np.zeros(len(y), int)}
    row["changed"][0] = 1
    parts = {w: {s: (np.arange(len(y)), {k: sign * v for k, v in pred.items()}, {}) for s in SEEDS}
             for w, sign in ((a, 1), (b, -1))}
    result = summarize(parts, {a: man, b: man}, {w: {"writer": row} for w in WRITERS}, 50)
    d = result["all"]
    for metric in ("within", "top1"):
        assert d[a][metric]["interaction"]["lo"] == 200 and d[b][metric]["interaction"]["hi"] == -200
        assert d[a][metric]["both_base"]["points"] == 50
        assert d["equal_writers"][metric]["interaction"]["points"] == 0
    assert d[a]["clear_reversal"] and d["equal_writers"]["opposing_direction_estimates"]
    assert d["equal_writers"]["decision"] == "inside one point"
    assert result["canonical_only"][a]["splits"][42]["answers"] == len(y) - 1
    print("PASS: probability isolation, grouped fits, symmetric switch, pairing, ties, reversal and cancellation")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    op = cli.add_mutually_exclusive_group(required=True)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--merge", action="store_true")
    op.add_argument("--part", choices=SEEDS, type=int)
    cli.add_argument("--writer", choices=WRITERS)
    cli.add_argument("--scores", nargs=2, metavar=("QWEN_SHA", "LLAMA_SHA"))
    cli.add_argument("--out-dir", type=Path, default=sc.OUT)
    cli.add_argument("--data-dir", type=Path, default=sc.DATA)
    cli.add_argument("--prov-dir", type=Path, default=sc.PROV)
    args = cli.parse_args()
    if args.self_test:
        return self_test()
    if args.part is not None and (not args.writer or not args.scores):
        cli.error("--part needs --writer and --scores from 101 --verify")
    _, manifests, digests = sc.load_inputs(args.data_dir, args.prov_dir)
    scores, hashes = sc.verified(args.out_dir, manifests, digests)
    if args.merge:
        merge(args.out_dir, manifests, scores, hashes)
    else:
        run_part(args, scores[args.writer], hashes)


if __name__ == "__main__":
    main()
