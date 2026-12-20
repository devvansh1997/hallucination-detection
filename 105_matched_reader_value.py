"""Compare matched readers on common confidence features, one Stokes fit per writer/seed.

The primary contrast is Qwen-Instruct minus LLaMA-Instruct on LLaMA-Base answers.
See docs/wave3/matched_readers.md. Run --merge on the workstation after all parts arrive.
"""
import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

m = importlib.import_module("104_matched_readers")
sc, prev, require = m.sc, m.s102, m.require
s100, s99 = prev.s100, prev.s99
Q, L = m.Q, m.L
ARMS = ("qwen", "base_old", "base_matched", "instruct_old", "instruct_matched")
PRIOR = ("prior_baseline", "prior_qwen", "prior_base")
METRICS = ("within", "top1")


def signature():
    return {**m.signature(), Path(__file__).name: sc.SHA(Path(__file__))}


def common_text(T, pid, scores, instr):
    """Same baseline for every reader. LLaMA-Base and Instruct use the very same token ids."""
    old = prev.text_inputs(T, pid, scores, "both")
    total = instr["nll"] * instr["ntok"]
    values = {"nll": instr["nll"], "total": total, "per_byte": total / instr["bytes"],
              "entropy": instr["entropy"]}
    _, group, counts = np.unique(pid, return_inverse=True, return_counts=True)
    extra = {}
    for k, v in values.items():
        extra["instruct_" + k] = v
        extra["instruct_" + k + "_relative"] = v - (np.bincount(group, weights=v) / counts)[group]
    return s99.TextInputs(old.texts, old.meaning, np.column_stack([old.evidence, *extra.values()]),
                          old.names + list(extra))


def load_features(role, w, man, meta):
    name = m.tag(role, w)
    path = m.FEATURES / (name + ".npz")
    require(sc.SHA(path) == meta[name]["feature_sha"], "feature checksum mismatch: " + name)
    with np.load(path) as z:
        for key in ("key", "beam", "prompt_id"):
            require(np.array_equal(man[key], z[key]), "feature rows differ: " + key)
        return {k: z[k] for k in m.FIELDS}


def extra_window(raw, offset):
    """Select nine consecutive states and the eight intervening updates from 104's union."""
    def block(k):
        width = m.s64.WIDTH - int(k.startswith("v"))
        part = raw[k][:, offset:offset + width]
        require(part.shape[1] == width and np.isfinite(part).all(), "incomplete window " + k)
        return part
    return {"core": block("core").astype(np.float32),
            "static": np.concatenate([block("q95"), block("q05")], axis=2).astype(np.float32),
            "velocity": np.concatenate([block("v95"), block("v05")], axis=2).astype(np.float32)}


def extend_base(pinned, tail):
    """Reuse layers 19..24 and their five updates. Tail starts at state 25 and update 24 -> 25."""
    offset = m.MATCH - m.OLD
    raw = {}
    for dst, src in zip(m.FIELDS, sc.s65.ARRAYS):
        raw[dst] = np.concatenate([pinned[src][:, offset:], tail[dst]], axis=1)
    return extra_window(raw, 0)


def all_layer_base(man, data, digests):
    root = Path(data).parent / "data-alllayers"
    digests["all_layers"] = sc.SHA(root / L / (sc.DS + "_alllayers.npz"))
    raw, y, pid = m.s64.load_alllayers(root, L, sc.DS)
    require(np.array_equal(y, man["label"]) and np.array_equal(pid, man["prompt_id"]),
            "all-layer rows differ from the writer manifest")
    # Compare the old window to the pinned features before shifting the center.
    with np.load(Path(data) / L / (sc.DS + "_phase2_features.npz")) as z:
        for k, src in zip(m.FIELDS, sc.s65.ARRAYS):
            width = m.s64.WIDTH - int(k.startswith("v"))
            v = raw[k][:, m.OLD:m.OLD + width]
            r = m.s64.feature_agreement({k: v}, {k: z[src]})[k]["corr"]
            require(r is not None and r > 0.999, "all-layer control failed for %s: %s" % (k, r))
            print("all-layer control", k, r, flush=True)
    return m.s64.window_feats(raw, m.MATCH)


def providers(D, w, data, man, meta, digests):
    """Yield one train-only PCA provider at a time. Never hold two readers' raw states together."""
    other = s100.OTHER[w]
    cross = prev.CROSS / ("%s_reads_%s" % (other, w)) / (sc.DS + "_window.npz")
    digests["cross"] = sc.SHA(cross)
    yield "qwen" if w == Q else "base_old", D.pop("H")
    yield "base_old" if w == Q else "qwen", s100.provider(
        s100.reader_feats(prev.CROSS, other, w, sc.DS, man["label"], man["prompt_id"]))
    if w == L:
        yield "base_matched", s100.provider(all_layer_base(man, data, digests))
    else:
        require(digests["cross"] == meta[m.tag("base", Q)]["control"]["original_sha"],
                "base overlap was checked against another file")
        with np.load(cross) as z:
            yield "base_matched", s100.provider(extend_base(z, load_features("base", w, man, meta)))
    raw = load_features("instruct", w, man, meta)
    yield "instruct_old", s100.provider(extra_window(raw, 0))
    yield "instruct_matched", s100.provider(extra_window(raw, m.MATCH - m.OLD))


def fit(D, T, readers, seed, expected_te):
    t0 = time.monotonic()
    y, pid = D["y"], D["pid"]
    tr, te = prev.split(pid, y, seed)
    require(np.array_equal(te, expected_te), "different held-out rows from 102")
    folds = s99.grouped_folds(pid[tr])
    ledger = s99.Ledger()
    ledger.record("outer", pid[tr], pid[te])
    cb = s99.crossfit_b(T, y, pid, tr, te, folds, seed, ledger)
    pred = {"baseline": cb["sB"][te]}
    info = {"baseline": cb["info"]}
    print("three-source baseline ready (%.0fs)" % (time.monotonic() - t0), flush=True)
    for arm, reader in readers:
        for a, b in folds:
            ledger.record("PCA " + arm, pid[tr[a]], np.r_[pid[tr[b]], pid[te]])
        Z = s100.bases(reader, tr, folds)
        del reader
        gc.collect()
        st = s99.run_stack(Z, cb, y, pid, tr, te, folds, ledger)
        del Z
        pred[arm] = st.pop("s")[te]
        if st["C_H"] == 0:
            require(np.array_equal(pred[arm], pred["baseline"]), "passthrough changed scores")
        info[arm] = st
        print(arm, "done (%.0fs)" % (time.monotonic() - t0), flush=True)
    require(set(pred) == {"baseline", *ARMS} and all(np.isfinite(v).all() for v in pred.values()),
            "missing arm or invalid score")
    info["ledger"] = ledger.n
    return pred, info


def paths(w, seed):
    return prev.part_path(sc.OUT, w, seed), prev.part_path(m.OUT, w, seed)


def prior(w, seed, man, hashes):
    old_path, _ = paths(w, seed)
    te, pred, info = prev.load_part(old_path, w, seed, man, hashes)
    reference = {"prior_baseline": pred["both_base"], "prior_qwen": pred["both_writer" if w == Q else "both_peer"],
                 "prior_base": pred["both_peer" if w == Q else "both_writer"]}
    return te, reference, info["inputs"]


def run_part(args, man, scores, hashes, instr, meta, receipts):
    start = time.monotonic()
    require(list(receipts.values()) == args.receipts, "GPU receipts differ from the checked wave")
    w, seed = args.writer, args.part
    old_path, dst = paths(w, seed)
    require(not dst.exists(), "part exists: " + str(dst))
    te, _, old_inputs = prior(w, seed, man, hashes)
    D, digests = s99.load_cell(w, sc.DS, args.data_dir, with_windows=False)
    require(np.array_equal(D["key"], man["key"]), "feature/manifest mismatch")
    digests["evidence"] = sc.SHA(args.data_dir / w / (sc.DS + "_text_evidence.npz"))
    require(all(old_inputs[k] == v for k, v in digests.items()), "pilot input version differs")
    T = common_text(D["T"], D["pid"], scores, instr)
    readers = providers(D, w, args.data_dir, man, meta, digests)
    pred, info = fit(D, T, readers, seed, te)
    require(old_inputs["cross"] == digests["cross"], "pilot cross-read version differs")
    report = {"writer": w, "seed": seed, "dataset": sc.DS, "receipts": receipts, "code": signature(),
              "prior": sc.SHA(old_path), "inputs": digests, "fits": info, "seconds": round(time.monotonic() - start, 1)}
    sc.save_new(dst, meta=json.dumps(report, allow_nan=False), te=te, key=man["key"][te],
                prompt_id=man["prompt_id"][te], label=man["label"][te], **pred)
    print("wrote", dst, report["seconds"], flush=True)


def load_part(w, seed, man, hashes, receipts):
    old_path, path = paths(w, seed)
    te, pred, _ = prior(w, seed, man, hashes)
    with np.load(path) as z:
        meta = json.loads(z["meta"].item())
        require(meta["writer"] == w and meta["seed"] == seed and meta["dataset"] == sc.DS and
                meta["receipts"] == receipts and meta["code"] == signature() and
                meta["prior"] == sc.SHA(old_path), "mixed versions in " + str(path))
        require(np.array_equal(te, z["te"]), "test split mismatch")
        for k in ("key", "label", "prompt_id"):
            require(np.array_equal(z[k], man[k][te]), "test row mismatch " + k)
        for k in ("baseline", *ARMS):
            pred[k] = z[k]
            require(pred[k].shape == te.shape and np.isfinite(pred[k]).all(), "invalid scores: " + k)
    return te, pred, meta


def contrasts(d):
    c = {**d, **{"gain_" + k: d[k] - d["baseline"] for k in ARMS}}
    c["old_gap_two_sources"] = d["prior_qwen"] - d["prior_base"]
    c["old_gap_three_sources"] = d["qwen"] - d["base_old"]
    c["matched_gap_base"] = d["qwen"] - d["base_matched"]
    c["matched_gap_instruct"] = d["qwen"] - d["instruct_matched"]
    c["depth_base"] = d["base_matched"] - d["base_old"]
    c["depth_instruct"] = d["instruct_matched"] - d["instruct_old"]
    c["tuning_old"] = d["instruct_old"] - d["base_old"]
    c["tuning_matched"] = d["instruct_matched"] - d["base_matched"]
    c["depth_by_tuning"] = c["depth_instruct"] - c["depth_base"]
    c["baseline_change"] = d["baseline"] - d["prior_baseline"]
    return c


def evaluate(draws, y, pid, predictions):
    scores = {k: {} for k in METRICS}
    for arm, pred in predictions.items():
        q, wins, pairs = s99.question_stats(pred, y, pid)
        ids, correct, _ = s99.top1_stats(pred, y, pid)
        require(len(q) and np.array_equal(q, ids), "different mixed questions")
        scores["within"][arm] = 100 * np.r_[wins.sum() / pairs.sum(), draws.ratio(q, wins, pairs)]
        scores["top1"][arm] = 100 * np.r_[correct.mean(), draws.ratio(q, correct, np.ones_like(correct))]
    return {k: contrasts(v) for k, v in scores.items()}, len(q), int(pairs.sum())


def decision(interval):
    lo, hi = interval["lo"], interval["hi"]
    if lo > 1:
        return "material Qwen advantage"
    if hi < -1:
        return "material LLaMA-Instruct advantage"
    if lo > -1 and hi < 1:
        return "difference bounded inside one point"
    return "magnitude unresolved"


def summarize(parts, man, scores, n_boot):
    ids = np.unique(man[L]["prompt_id"])
    require(np.array_equal(ids, np.unique(man[Q]["prompt_id"])), "different question universes")
    draws = s99.Draws(ids, n_boot, seed=0)
    results = {}
    for subset in ("all", "canonical_only"):
        result = {}
        for w in (L, Q):
            details, runs = {}, []
            for seed in prev.SEEDS:
                te, pred, _ = parts[w][seed]
                if subset == "canonical_only":
                    keep = scores[w]["writer"]["changed"][te] == 0
                    te, pred = te[keep], {k: v[keep] for k, v in pred.items()}
                r, n, pairs = evaluate(draws, man[w]["label"][te], man[w]["prompt_id"][te], pred)
                details[seed] = {"answers": len(te), "mixed_questions": n, "pairs": pairs,
                                 **{k: {a: float(v[0]) for a, v in d.items()} for k, d in r.items()}}
                runs.append(r)
            result[w] = {k: {a: prev.interval(v) for a, v in d.items()} for k, d in prev.average(runs).items()}
            result[w]["splits"] = details
        results[subset] = result
    results["primary"] = results["all"][L]["within"]["matched_gap_instruct"]
    results["decision"] = decision(results["primary"])
    return results


def merge(man, scores, hashes, receipts):
    parts = {}
    for w in (L, Q):
        parts[w] = {s: load_part(w, s, man[w], hashes, receipts) for s in prev.SEEDS}
        ref = parts[w][prev.SEEDS[0]][2]["inputs"]
        require(all(v[2]["inputs"] == ref for v in parts[w].values()), "mixed input versions " + w)
    report = {"code": signature(), "receipts": receipts, "scores": hashes, "paired_draws": s99.N_BOOT,
              "units": "points, paired 95% percentile intervals conditional on fitted splits",
              "parts": {w: {s: v[2] for s, v in by.items()} for w, by in parts.items()},
              **summarize(parts, man, scores, s99.N_BOOT)}
    print("Primary: Qwen - LLaMA-Instruct on LLaMA-Base answers", report["primary"], report["decision"])
    for w in (L, Q):
        for k in ("matched_gap_instruct", "gain_qwen", "gain_instruct_matched", "depth_base", "tuning_matched"):
            stats = report["all"][w]
            print(w, k, *("%s %+.2f [%+.2f, %+.2f]" % (metric, *stats[metric][k].values()) for metric in METRICS))
    tmp = m.OUT / ("summary.%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    tmp.replace(m.OUT / "summary.json")


def self_test():
    # Reconstruct the shifted window two ways and check the exact velocity boundary.
    rng = np.random.default_rng(412)
    raw = {k: rng.normal(size=(8, 12 - int(k.startswith("v")), 5)) for k in m.FIELDS}
    pinned = {b: raw[a][:, :9 - int(a.startswith("v"))] for a, b in zip(m.FIELDS, sc.s65.ARRAYS)}
    tail = {k: v[:, -3:] for k, v in raw.items()}
    shifted = extra_window(raw, 3)
    for k, v in extend_base(pinned, tail).items():
        assert np.array_equal(v, shifted[k])
    np.testing.assert_array_equal(shifted["velocity"][:, :, :5], raw["v95"][:, 3:].astype(np.float32))
    D = s99.synthetic(90, 0.7, 0.5, 42, n_beam=4, d_h=8)
    pid, y = D["pid"], D["y"]
    n = len(y)
    names = ["log_words", "log_tokens", "empty", "sib_rougeL_mean", "sib_agree_frac", "nll_mean", "nll_total"]
    D["T"] = s99.TextInputs(D["T"].texts, D["T"].meaning, rng.random((n, len(names))), names)
    row = {"ntok": rng.integers(1, 20, n), "bytes": rng.integers(1, 80, n), "eos": np.zeros(n),
           "nll": rng.random(n), "entropy": rng.random(n), "changed": np.zeros(n)}
    scores = {"writer": row, "peer": row}
    T = common_text(D["T"], pid, scores, row)
    assert T.names[-8] == "instruct_nll" and np.array_equal(T.evidence[:, -8:], T.evidence[:, -16:-8])
    _, te = prev.split(pid, y, 42)
    pred, _ = fit(D, T, ((arm, D["H"]) for arm in ARMS), 42, te)
    for arm in ARMS:
        np.testing.assert_array_equal(pred[arm], pred["qwen"])
    # Opposite effects across writers must stay separate. Check ties and decomposition.
    pid = np.repeat(np.arange(40), 4)
    y = np.tile([0, 0, 1, 1], 40)
    sim = {k: np.zeros_like(y) for k in ("baseline", *ARMS, *PRIOR)}
    sim.update(qwen=y, base_old=-y, base_matched=y, instruct_matched=-y)
    parts = {w: {seed: (np.arange(len(y)), {k: sign * v for k, v in sim.items()}, {}) for seed in prev.SEEDS}
             for w, sign in [(L, 1), (Q, -1)]}
    man = {w: {"label": y, "prompt_id": pid} for w in (Q, L)}
    row["changed"] = np.zeros(len(y))
    row["changed"][0] = 1
    report = summarize(parts, man, {w: scores for w in (L, Q)}, 50)
    assert report["decision"] == "material Qwen advantage"
    for metric in METRICS:
        a = report["all"][L][metric]
        assert a["matched_gap_instruct"]["lo"] == 100 and a["baseline"]["points"] == 50
        assert a["depth_base"]["points"] == 100 and a["tuning_matched"]["points"] == -100
        assert report["all"][Q][metric]["matched_gap_instruct"]["hi"] == -100
    assert report["canonical_only"][Q]["splits"][0]["answers"] == len(y) - 1
    assert decision({"lo": -1, "hi": 0.3}) == "magnitude unresolved"
    print("PASS: windows, identical readers, grouped stacks, paired directions, tie credit, sensitivity and margin")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--part", type=int, choices=prev.SEEDS)
    op.add_argument("--merge", action="store_true")
    p.add_argument("--writer", choices=(L, Q))
    p.add_argument("--receipts", nargs=3)
    p.add_argument("--data-dir", type=Path, default=sc.DATA)
    p.add_argument("--prov-dir", type=Path, default=sc.PROV)
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.part is not None and (not args.writer or not args.receipts):
        p.error("--part needs --writer and --receipts from 104 --verify")
    _, man, scores, hashes = m.inputs(args.data_dir, args.prov_dir, sc.OUT)
    instr, meta, receipts = m.verified(m.OUT, man, scores, hashes)
    if args.merge:
        merge(man, scores, hashes, receipts)
    else:
        w = args.writer
        run_part(args, man[w], scores[w], hashes, instr[w], meta, receipts)


if __name__ == "__main__":
    main()
