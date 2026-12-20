"""
100_hidden_state_value.py -- W2-E7 / W2-E4 / W2-E8: what is the gain of hidden states made of?

Design: docs/wave2/W2-E7_design.md. Built on 99_incremental_value.py (same splits, text baseline B, stack,
tuning and question bootstrap); nothing in 99 is changed.

Experiments (--exp):
  reader   Whose hidden states? B plus the generator's own states, against B plus the states of a DIFFERENT
           model reading the same answers (65_extract_cross_read.py). Readers: B, BH_own, BH_reader, BH_both,
           H_own, H_reader, and a control: BH_reader plus the generator's states shuffled within question.
  falcon   "reader" with Falcon-H1 as the model reading the answers (TruthfulQA and TyDiQA-GP only).
  labels   How many labels? B, B+H and H alone trained on a share of the training questions. The PCA basis is
           fitted on all training answers because it needs no labels.
Stages:
  --part S     one seed (a CPU job on the cluster), saved under parts/
  --merge      aggregate the 5 seeds (light: reads the parts only, runs anywhere)
  --breakdown  where does the gain sit? pair-level strata from 99's saved predictions (no fitting)
  --self-test  synthetic data only

  python 100_hidden_state_value.py --self-test
  python 100_hidden_state_value.py --exp reader --model_folder llama-3.1-8b --dataset tydiqa_gp --part 42
  python 100_hidden_state_value.py --exp reader --merge
  python 100_hidden_state_value.py --breakdown --data-dir ../data-local
"""
import argparse
import gc
import importlib.util
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s99 = _load("s99", "99_incremental_value.py")
OUT_DIR = os.path.join(HERE, "results", "hidden_state_value")
OTHER = {"qwen-2.5-7b-instruct": "llama-3.1-8b", "llama-3.1-8b": "qwen-2.5-7b-instruct"}
FALCON = "falcon-h1-7b-base"
READER_EXPS = ("reader", "falcon")       # same computation; only the model that reads the answers differs
FRACS = (0.05, 0.10, 0.25, 0.50, 1.0)
REPEATS = 3                # subsamples per seed at every share below 1
MIN_MIXED = 24             # a share is skipped when fewer labelled questions have both a right and a wrong answer
N_PERM = 5
SCRIPT_SHA256 = s99.sha256_file(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

def reader_feats(cross_dir, reader, generator, dataset, y, pid):
    """The reader's hidden states while it reads the generator's answers, in the generator's row order."""
    z = np.load(os.path.join(cross_dir, "%s_reads_%s" % (reader, generator), "%s_window.npz" % dataset))
    if not np.array_equal(z["generator_row"], np.arange(len(y))):
        raise SystemExit("cross-read file does not cover every answer in order")
    if not (np.array_equal(z["label"].astype(int), y) and np.array_equal(z["prompt_id"].astype(np.int64), pid)):
        raise SystemExit("cross-read labels or question ids differ from the feature file")
    cat = lambda a, b: np.concatenate([z[a].astype(np.float32), z[b].astype(np.float32)], axis=2)
    feats = {"core": z["static_max"].astype(np.float32), "static": cat("static_q95", "static_q05"),
             "velocity": cat("velocity_q95", "velocity_q05")}
    for k, v in feats.items():
        if not np.isfinite(v).all():
            raise SystemExit("non-finite values in the cross-read %s" % k)
    return feats


def provider(feats):
    m = s99.mods()
    spec = m["s44"].CONDITION_SPECS[s99.CONDITION]
    return lambda fit: m["s61"].build("flat_pca", feats, spec, np.asarray(fit), 0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# experiment 1: own states or any good reader's?
# ---------------------------------------------------------------------------------------------

def split(D, c, seed):
    tr, te = c["question_split"](D["is_known"], D["pid"], len(D["y"]), seed)
    return np.asarray(tr, dtype=int), np.asarray(te, dtype=int)


def bases(H, tr, folds):
    Z = {k: H(tr[a]) for k, (a, b) in enumerate(folds)}
    Z["tr"] = H(tr)
    return Z


def run_reader_seed(D, c, seed, n_perm, log=print):
    """D["H"]() and D["H_reader"]() return providers (fit rows -> Z); each is loaded, used and dropped in turn
    so both models' raw states never sit in memory together."""
    y, pid = D["y"], D["pid"]
    t0 = time.time()
    ledger = s99.Ledger()
    tr, te = split(D, c, seed)
    folds = s99.grouped_folds(pid[tr])
    cb = s99.crossfit_b(D["T"], y, pid, tr, te, folds, seed, ledger)
    log("  seed %d: B fitted (%.0fs)" % (seed, time.time() - t0))
    Z = {}
    for who in ("own", "reader"):
        H = D["H" if who == "own" else "H_reader"]()
        Z[who] = bases(H, tr, folds)
        del H
        gc.collect()
        log("  seed %d: %s bases fitted (%.0fs)" % (seed, who, time.time() - t0))
    join = lambda a, b: {k: np.hstack([a[k], b[k]]) for k in a}
    S, info = {"B": cb["sB"]}, {}
    sets = {"own": Z["own"], "reader": Z["reader"], "both": join(Z["reader"], Z["own"])}
    for who, Zs in sets.items():
        st = s99.run_stack(Zs, cb, y, pid, tr, te, folds, ledger)
        S["BH_" + who] = st["s"]
        info["BH_" + who] = {k: v for k, v in st.items() if k != "s"}
        log("  seed %d: B+H %s done (%.0fs)" % (seed, who, time.time() - t0))
    for who in ("own", "reader"):
        ha = s99.run_h_alone(Z[who], y, pid, tr, te, folds, seed, ledger)
        S["H_" + who] = ha["s"]
        info["H_" + who] = {k: v for k, v in ha.items() if k != "s"}
    del sets
    rng = np.random.default_rng(2000 + int(seed))
    perms = [s99.within_question_perm(pid, rng) for _ in range(n_perm)]

    def one(pm):
        Zp = {k: np.hstack([Z["reader"][k], Z["own"][k][pm]]) for k in Z["own"]}
        return s99.run_stack(Zp, cb, y, pid, tr, te, folds, s99.Ledger())["s"]
    for i, pm in enumerate(perms):
        S["ctl%d" % i] = one(pm)
    w = lambda a: 100 * s99.within_auroc(S[a][te], y[te], pid[te])
    log("  seed %d: B %.2f | own %.2f | reader %.2f | both %.2f (%.0fs)" % (
        seed, w("B"), w("BH_own"), w("BH_reader"), w("BH_both"), time.time() - t0))
    return [{"seed": int(seed), "te": te, "info": info, "S": S, "ledger_n": ledger.n}]


# ---------------------------------------------------------------------------------------------
# experiment 2: share of the labels
# ---------------------------------------------------------------------------------------------

def n_mixed(y, pid, rows):
    return int(sum(0 < y[rows][pid[rows] == q].mean() < 1 for q in np.unique(pid[rows])))


def run_labels_seed(D, c, seed, n_perm=0, log=print, fracs=FRACS, repeats=REPEATS):
    """One entry per (share, repeat). Subsets are nested within a repeat: the 10% questions are among the 25%."""
    y, pid = D["y"], D["pid"]
    t0 = time.time()
    tr, te = split(D, c, seed)
    H = D["H"]()
    Ztr = H(tr)                                  # label-free, training answers only
    del H
    gc.collect()
    log("  seed %d: basis fitted (%.0fs)" % (seed, time.time() - t0))
    out, qs = [], np.unique(pid[tr])
    for rep in range(repeats):
        order = np.random.default_rng([3000 + int(seed), rep]).permutation(qs)
        for f in fracs:
            if f >= 1 and rep > 0:
                continue
            keep = order[:max(1, int(round(f * len(qs))))]
            sub = tr[np.isin(pid[tr], keep)]
            nm = n_mixed(y, pid, sub)
            row = {"seed": int(seed), "rep": rep, "frac": f, "n_questions": int(len(keep)), "n_mixed_train": nm,
                   "te": te}
            if nm < MIN_MIXED:
                log("  seed %d rep %d: %3.0f%% skipped, %d mixed training questions" % (seed, rep, 100 * f, nm))
                out.append(dict(row, skipped=True))
                continue
            ledger = s99.Ledger()
            folds = s99.grouped_folds(pid[sub])
            cb = s99.crossfit_b(D["T"], y, pid, sub, te, folds, seed, ledger)
            Zs = {k: Ztr for k in list(range(len(folds))) + ["tr"]}
            st = s99.run_stack(Zs, cb, y, pid, sub, te, folds, ledger)
            ha = s99.run_h_alone(Zs, y, pid, sub, te, folds, seed, ledger)
            S = {"B": cb["sB"], "BH": st["s"], "H": ha["s"]}
            w = {a: 100 * s99.within_auroc(S[a][te], y[te], pid[te]) for a in S}
            log("  seed %d rep %d: %3.0f%% (%d questions, %d mixed) B %.2f  B+H %.2f  H %.2f  C_H %g (%.0fs)" % (
                seed, rep, 100 * f, len(keep), nm, w["B"], w["BH"], w["H"], st["C_H"], time.time() - t0))
            out.append(dict(row, S=S, info={"C_H": st["C_H"], "C_h_alone": ha["C"]}, ledger_n=ledger.n))
    return out


# ---------------------------------------------------------------------------------------------
# aggregation (needs the parts only)
# ---------------------------------------------------------------------------------------------

def metrics(draws, e, base):
    """Points and bootstrap draws of every reader in one entry."""
    te = e["te"]
    conf = (base["nll"][te], base["sib"][te])
    pt, bt = {}, {}
    for a, v in e["S"].items():
        pt[a], bt[a] = s99.seed_metrics(draws, v[te], base["y"][te], base["pid"][te], conf)
    return pt, bt


def merge_reader(base, entries, n_boot):
    draws = s99.Draws(base["pid"], n_boot, seed=0)
    P, B = zip(*[metrics(draws, e, base) for e in entries])
    P, B = list(P), list(B)
    names = list(P[0])
    ctl = [a for a in names if a.startswith("ctl")]
    con = lambda a, b, m="within": s99.contrast(P, B, a, b, m)
    C = {"own_minus_B": con("BH_own", "B"), "reader_minus_B": con("BH_reader", "B"),
         "own_minus_reader": con("BH_own", "BH_reader"), "both_minus_reader": con("BH_both", "BH_reader"),
         "both_minus_own": con("BH_both", "BH_own"), "Hown_minus_Hreader": con("H_own", "H_reader"),
         "own_minus_reader_conf": con("BH_own", "BH_reader", "conf"),
         "reader_minus_B_conf": con("BH_reader", "B", "conf")}
    return {"readers": {a: {m: 100 * float(np.nanmean([p[a][m] for p in P])) for m in ("within", "pooled", "top1", "conf")}
                        for a in names if a not in ctl},
            "contrasts": C, "control_deltas": [con(a, "BH_reader")["delta"] for a in ctl],
            "own_minus_reader_per_seed": [100 * (p["BH_own"]["within"] - p["BH_reader"]["within"]) for p in P],
            "n_mixed_test": [p["B"]["n_mixed"] for p in P], "per_seed": [e["info"] for e in entries]}


def merge_labels(base, entries, n_boot):
    draws = s99.Draws(base["pid"], n_boot, seed=0)
    seeds = sorted({e["seed"] for e in entries})
    got, res = {}, {}
    for f in sorted({e["frac"] for e in entries}):
        es = [e for e in entries if e["frac"] == f]
        ok = [e for e in es if not e.get("skipped")]
        r = {"n_questions": float(np.mean([e["n_questions"] for e in es])),
             "n_mixed_train": float(np.mean([e["n_mixed_train"] for e in es])), "runs": len(ok), "skipped": len(es) - len(ok)}
        if len(ok) == len(es):                    # a share is reported only if no draw was skipped
            P, B = map(list, zip(*[metrics(draws, e, base) for e in ok]))
            got[f] = (P, B)
            r.update({"within": {a: 100 * float(np.mean([p[a]["within"] for p in P])) for a in ("B", "BH", "H")},
                      "BH_minus_B": s99.contrast(P, B, "BH", "B"), "H_minus_B": s99.contrast(P, B, "H", "B")})
        res["%g" % f] = r
    trend = {}
    if 1.0 in got:
        g = lambda f, i: 100 * np.mean([b["BH"]["within"] - b["B"]["within"] for b in got[f][i]], axis=0)
        for f in got:
            if f < 1:
                d = g(f, 1) - g(1.0, 1)
                trend["%g" % f] = {"delta": res["%g" % f]["BH_minus_B"]["delta"] - res["1"]["BH_minus_B"]["delta"],
                                   "ci90": [float(x) for x in np.nanpercentile(d, [5, 95])],
                                   "ci95": [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]}
    return {"shares": res, "gain_minus_gain_at_full": trend, "seeds": seeds}


MERGE = {"reader": merge_reader, "falcon": merge_reader, "labels": merge_labels}
RUN = {"reader": run_reader_seed, "falcon": run_reader_seed, "labels": run_labels_seed}


def join_readers(a, b):
    """One seed's "reader" and "falcon" entries as one entry, so the two readers can be compared pair by pair.
    B and B+own were computed in both jobs and must agree."""
    te = a["te"]
    if not np.array_equal(te, b["te"]):
        raise SystemExit("the two reader runs scored different rows")
    for k in ("B", "BH_own"):
        if not np.corrcoef(a["S"][k][te], b["S"][k][te])[0, 1] > 0.999:
            raise SystemExit("the two reader runs disagree on %s" % k)
    S = {"B": a["S"]["B"], "BH_own": a["S"]["BH_own"], "H_own": a["S"]["H_own"]}
    for who, e in (("other", a), ("falcon", b)):
        S["BH_" + who], S["H_" + who] = e["S"]["BH_reader"], e["S"]["H_reader"]
    return {"seed": a["seed"], "te": te, "S": S}


def three_readers(out_dir):
    """Own, the other model and Falcon as the source of the hidden states, on the same pairs."""
    seeds, out = [int(s) for s in s99.canonical()["seeds"]], {}
    for mo in s99.MODELS:
        for ds in s99.DATASETS:
            pp = [[part_path(out_dir, e, mo, ds, s) for e in READER_EXPS] for s in seeds]
            if not all(os.path.exists(p) for q in pp for p in q):
                continue
            parts = [[pickle.load(open(p, "rb")) for p in q] for q in pp]
            if len({str(x["inputs_sha256"]) for q in parts for x in q}) != 1:
                raise SystemExit("%s/%s: parts were computed on different inputs" % (mo, ds))
            es = [join_readers(q[0]["entries"][0], q[1]["entries"][0]) for q in parts]
            base = parts[0][0]["base"]
            draws = s99.Draws(base["pid"], s99.N_BOOT, seed=0)
            Pt, Bt = map(list, zip(*[metrics(draws, e, base) for e in es]))
            pairs = [("BH_falcon", "B"), ("BH_own", "BH_falcon"), ("BH_other", "BH_falcon"), ("BH_own", "BH_other"),
                     ("H_own", "H_falcon"), ("H_other", "H_falcon")]
            r = {"within": {a: 100 * float(np.mean([p[a]["within"] for p in Pt])) for a in Pt[0]},
                 "contrasts": {"%s - %s" % q: s99.contrast(Pt, Bt, *q) for q in pairs}}
            out["%s/%s" % (mo, ds)] = r
            print("%s %s  %s" % (mo, ds, {a: round(v, 2) for a, v in r["within"].items()}))
            for k, x in r["contrasts"].items():
                print("   %-24s %+.2f [%+.2f, %+.2f]" % (k, x["delta"], x["ci90"][0], x["ci90"][1]))
    json.dump(out, open(os.path.join(out_dir, "three_readers.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------
# real runs
# ---------------------------------------------------------------------------------------------

def part_path(out_dir, exp, mo, ds, seed):
    return os.path.join(out_dir, "parts", "%s_%s_%s_seed%d.pkl" % (exp, mo, ds, seed))


def check_against_99(mo, ds, seed, entry, key):
    """B and B+H(own) must reproduce 99's saved scores for this seed (both are the same computation)."""
    p = os.path.join(s99.OUT_DIR, "iv_%s_%s_predictions.npz" % (mo, ds))
    z = np.load(p)
    if not np.array_equal(z["key"], key):
        raise SystemExit("99's predictions follow another row order")
    te, out = entry["te"], {}
    for a, b in (("B", "B"), ("BH_own", "BH")):
        u, v = entry["S"][a][te], z["%s__seed%d" % (b, seed)][te]
        out[a] = {"max_abs_diff": float(np.max(np.abs(u - v))), "corr": float(np.corrcoef(u, v)[0, 1])}
        if not out[a]["corr"] > 0.999:
            raise SystemExit("seed %d: %s does not reproduce 99's scores (%s)" % (seed, a, out[a]))
    return out


def run_part(exp, mo, ds, data_dir, cross_dir, out_dir, seed, n_perm):
    t0 = time.time()
    D, dig = s99.load_cell(mo, ds, data_dir, with_windows=False)
    own = [D["H"]]
    D["y"], D["pid"] = np.asarray(D["y"]), np.asarray(D["pid"])
    D["H"] = own.pop                             # hands the provider over once, so its raw states can be freed
    if exp in READER_EXPS:
        who = FALCON if exp == "falcon" else OTHER[mo]
        D["H_reader"] = lambda: provider(reader_feats(cross_dir, who, mo, ds, D["y"], D["pid"]))
    print("[%s/%s] %s seed %d | %d answers | loaded in %.0fs" % (mo, ds, exp, seed, len(D["y"]), time.time() - t0),
          flush=True)
    entries = RUN[exp](D, s99.canonical(), seed, n_perm,
                       log=lambda s: print(s, flush=True))
    rep = check_against_99(mo, ds, seed, entries[0], D["key"]) if exp in READER_EXPS else None
    if rep:
        print("  reproduces 99: %s" % json.dumps(rep), flush=True)
    r = {"exp": exp, "model_folder": mo, "dataset": ds, "seed": seed, "entries": entries, "inputs_sha256": dig,
         "script_sha256": SCRIPT_SHA256, "script99_sha256": s99.SCRIPT_SHA256, "reproduces_99": rep,
         "base": {"y": D["y"], "pid": D["pid"], "nll": np.asarray(D["conf"][0]), "sib": np.asarray(D["conf"][1]),
                  "key": D["key"]}, "elapsed_seconds": round(time.time() - t0, 1)}
    dst = part_path(out_dir, exp, mo, ds, seed)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        pickle.dump(r, f, protocol=4)
    os.replace(dst + ".tmp", dst)
    print("wrote %s (%.0fs)" % (dst, time.time() - t0), flush=True)


def merge(exp, out_dir):
    seeds = [int(s) for s in s99.canonical()["seeds"]]
    for mo in s99.MODELS:
        for ds in s99.DATASETS:
            pp = [part_path(out_dir, exp, mo, ds, s) for s in seeds]
            have = [os.path.exists(p) for p in pp]
            if not all(have):
                print("%-22s %-10s %d/%d seeds, not merged" % (mo, ds, sum(have), len(seeds)))
                continue
            parts = [pickle.load(open(p, "rb")) for p in pp]
            for k in ("inputs_sha256", "script_sha256", "script99_sha256"):
                if len({str(p[k]) for p in parts}) != 1:
                    raise SystemExit("%s/%s: parts disagree on %s" % (mo, ds, k))
            res = MERGE[exp](parts[0]["base"], [e for p in parts for e in p["entries"]], s99.N_BOOT)
            res.update({"exp": exp, "model_folder": mo, "dataset": ds, "n_boot": s99.N_BOOT, "complete": True,
                        "inputs_sha256": parts[0]["inputs_sha256"], "script_sha256": parts[0]["script_sha256"],
                        "reproduces_99": [p["reproduces_99"] for p in parts],
                        "parts_seconds": [p["elapsed_seconds"] for p in parts]})
            json.dump(res, open(os.path.join(out_dir, "%s_%s_%s.json" % (exp, mo, ds)), "w"), indent=1)
            fm = lambda x: "%+.2f [%+.2f, %+.2f]" % (x["delta"], x["ci90"][0], x["ci90"][1])
            if exp in READER_EXPS:
                C = res["contrasts"]
                print("%-22s %-10s B %.2f | own-B %s | reader-B %s | own-reader %s | both-reader %s | control %s" % (
                    mo, ds, res["readers"]["B"]["within"], fm(C["own_minus_B"]), fm(C["reader_minus_B"]),
                    fm(C["own_minus_reader"]), fm(C["both_minus_reader"]),
                    ["%.2f" % d for d in res["control_deltas"]]))
            else:
                print("%s %s" % (mo, ds))
                for f, r in res["shares"].items():
                    print("   %5.0f%%  %s" % (100 * float(f), "skipped (%d of %d draws)" % (r["skipped"], r["skipped"] + r["runs"])
                          if "within" not in r else "B %.2f  B+H %.2f  H %.2f  gain %s" % (
                              r["within"]["B"], r["within"]["BH"], r["within"]["H"], fm(r["BH_minus_B"]))))


# ---------------------------------------------------------------------------------------------
# breakdown of 99's gain (no fitting)
# ---------------------------------------------------------------------------------------------

def pair_table(y, pid, te, nll, sib, ntok, sB, sBH):
    """Every (wrong, right) pair of the same test question, with what each cue says about it."""
    cols = {k: [] for k in ("q", "nll_misleads", "sib_misleads", "len", "n_wrong", "gapB", "hB", "hBH")}
    y, pid, nll, sib, ntok, sB, sBH = (np.asarray(v)[te] for v in (y, pid, nll, sib, ntok, sB, sBH))
    for q in np.unique(pid):
        g = np.where(pid == q)[0]
        w, r = g[y[g] == 1], g[y[g] == 0]
        if not len(w) or not len(r):
            continue
        W, R = [m.ravel() for m in np.meshgrid(w, r, indexing="ij")]
        half = lambda s: (s[W] > s[R]) + 0.5 * (s[W] == s[R])
        cols["q"].append(np.full(len(W), q))
        cols["nll_misleads"].append(nll[W] <= nll[R])
        cols["sib_misleads"].append(sib[W] >= sib[R])
        cols["len"].append(np.sign(ntok[W] - ntok[R]))
        cols["n_wrong"].append(np.full(len(W), len(w)))
        cols["gapB"].append(np.abs(sB[W] - sB[R]))
        cols["hB"].append(half(sB))
        cols["hBH"].append(half(sBH))
    return {k: np.concatenate(v) for k, v in cols.items()}


def strata(t):
    n, s = t["nll_misleads"], t["sib_misleads"]
    lo, hi = np.percentile(t["gapB"], [100 / 3, 200 / 3])
    return {"all": np.ones(len(n), bool),
            "cues: both point the right way": ~n & ~s, "cues: only likelihood misleads": n & ~s,
            "cues: only agreement misleads": ~n & s, "cues: both mislead": n & s,
            "length: wrong answer shorter": t["len"] < 0, "length: same": t["len"] == 0,
            "length: wrong answer longer": t["len"] > 0,
            "question: 1-3 of 10 wrong": t["n_wrong"] <= 3,
            "question: 4-6 of 10 wrong": (t["n_wrong"] > 3) & (t["n_wrong"] <= 6),
            "question: 7-9 of 10 wrong": t["n_wrong"] > 6,
            "text score gap: small": t["gapB"] <= lo, "text score gap: medium": (t["gapB"] > lo) & (t["gapB"] <= hi),
            "text score gap: large": t["gapB"] > hi}


def breakdown_cell(y, pid, nll, sib, ntok, S, n_boot=s99.N_BOOT):
    """S: list of (te, sB, sBH). Question bootstrap shared across seeds, as in 99."""
    draws = s99.Draws(pid, n_boot, seed=0)
    acc = {}
    for te, sB, sBH in S:
        t = pair_table(y, pid, te, nll, sib, ntok, sB, sBH)
        ids, inv = np.unique(t["q"], return_inverse=True)
        for name, m in strata(t).items():
            f = lambda v: np.bincount(inv[m], weights=v[m].astype(float), minlength=len(ids))
            n, b, h = f(np.ones(len(m))), f(t["hB"]), f(t["hBH"])
            fixed, broke = f((t["hB"] < 0.5) & (t["hBH"] > 0.5)), f((t["hB"] > 0.5) & (t["hBH"] < 0.5))
            if n.sum() == 0:
                continue
            acc.setdefault(name, []).append({
                "share": n.sum() / len(m), "B": b.sum() / n.sum(), "BH": h.sum() / n.sum(), "n": n.sum(),
                "fixed": fixed.sum() / n.sum(), "broke": broke.sum() / n.sum(),
                "draw": draws.ratio(ids, h - b, n)})
    out = {}
    for name, v in acc.items():
        d = 100 * np.nanmean(np.stack([x["draw"] for x in v]), axis=0)
        d = d[np.isfinite(d)]
        mean = lambda k: 100 * float(np.mean([x[k] for x in v]))
        out[name] = {"share_of_pairs": mean("share"), "pairs_per_seed": float(np.mean([x["n"] for x in v])),
                     "B": mean("B"), "BH": mean("BH"), "gain": mean("BH") - mean("B"), "fixed": mean("fixed"),
                     "broke": mean("broke"), "ci90": [float(x) for x in np.percentile(d, [5, 95])]}
    return out


def breakdown(data_dir, out_dir):
    import torch
    os.makedirs(out_dir, exist_ok=True)
    s97, s98 = s99.mods()["s97"], s99.mods()["s98"]
    c, res = s99.canonical(), {}
    for mo in s99.MODELS:
        for ds in s99.DATASETS:
            seq = torch.load(os.path.join(data_dir, mo, "%s_sequences_v1.pt" % ds), weights_only=False)
            man = s97.build_manifest(seq)
            ev = s98.load_evidence(s98.out_path(data_dir, mo, ds), man)
            nll, _ = s99.mods()["s94"].load_answer_nll(data_dir, mo, ds, man["prompt_id"])
            sib = ev["evidence"][:, list(ev["evidence_names"]).index("sib_rougeL_mean")]
            z = np.load(os.path.join(s99.OUT_DIR, "iv_%s_%s_predictions.npz" % (mo, ds)))
            if not np.array_equal(z["key"], man["key"]):
                raise SystemExit("row order differs")
            S = []
            for sd in c["seeds"]:
                sB = z["B__seed%d" % sd]
                sBH = z["BH__seed%d" % sd]
                te = np.where(np.isfinite(sBH))[0]        # only test rows carry a B+H score
                S.append((te, sB, sBH))
            r = breakdown_cell(man["label"], man["prompt_id"], nll, sib, man["n_tokens"], S)
            ref = json.load(open(os.path.join(s99.OUT_DIR, "iv_%s_%s.json" % (mo, ds))))["contrasts"]["BH_minus_B"]["delta"]
            if abs(r["all"]["gain"] - ref) > 0.01:
                raise SystemExit("%s/%s: overall gain %.3f, 99 reported %.3f" % (mo, ds, r["all"]["gain"], ref))
            res["%s/%s" % (mo, ds)] = r
    json.dump(res, open(os.path.join(out_dir, "breakdown.json"), "w"), indent=1)
    for name in next(iter(res.values())):
        print("\n" + name)
        for k, r in res.items():
            if name in r:
                x = r[name]
                print("   %-34s %5.1f%% of pairs  B %5.1f  gain %+6.2f [%+6.2f, %+6.2f]  fixed %4.1f  broke %4.1f" % (
                    k, x["share_of_pairs"], x["B"], x["gain"], x["ci90"][0], x["ci90"][1], x["fixed"], x["broke"]))


# ---------------------------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------------------------

def self_test():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)
        ok = ok and bool(cond)

    c = s99.canonical()
    quiet = lambda s: None

    def prep(D, H_reader=None):
        own = D["H"]
        D = dict(D, H=lambda: own)
        if H_reader is not None:
            D["H_reader"] = lambda: (lambda fit: H_reader)
        base = {"y": D["y"], "pid": D["pid"], "nll": D["conf"][0], "sib": D["conf"][1]}
        return D, base

    raw = s99.synthetic(500, 1.6, 1.0, 1)
    H0 = raw["H"](None)
    noise = np.random.default_rng(9).normal(size=H0.shape)
    go = lambda Hr, n_perm: (lambda D, b: merge_reader(b, [e for s in (42, 0, 1) for e in
                             run_reader_seed(D, c, s, n_perm, log=quiet)], 400))(*prep(raw, Hr))
    r = go(noise, 2)
    C = r["contrasts"]
    check(C["own_minus_reader"]["ci90"][0] > 2, "signal only in own states: own beats reader (%+.1f)" % C["own_minus_reader"]["delta"])
    check(C["both_minus_reader"]["ci90"][0] > 2, "signal only in own states: own adds on top of reader")
    check(abs(C["reader_minus_B"]["delta"]) < 1, "a noise reader adds nothing")
    check(max(abs(d) for d in r["control_deltas"]) < 1.5, "shuffled own states add nothing on top of the reader")
    r = go(H0 @ np.linalg.qr(np.random.default_rng(3).normal(size=(H0.shape[1],) * 2))[0], 0)
    check(abs(r["contrasts"]["own_minus_reader"]["delta"]) < 1, "same information in another basis: own and reader tie (%+.2f)"
          % r["contrasts"]["own_minus_reader"]["delta"])
    ref = s99.run_seed(dict(raw, passage_drop={}), {"canonical": c, "n_perm": 0}, "full", 42, log=quiet)
    D, b = prep(raw, noise)
    e = run_reader_seed(D, c, 42, 0, log=quiet)[0]
    check(np.array_equal(e["S"]["BH_own"][e["te"]], ref["S"]["BH"][ref["te"]]) and np.array_equal(e["te"], ref["te"]),
          "B+H(own) is identical to 99's B+H")

    e2 = run_reader_seed(prep(raw, H0)[0], c, 42, 0, log=quiet)[0]
    j = join_readers(e, e2)
    check(np.array_equal(j["S"]["BH_other"], e["S"]["BH_reader"], equal_nan=True)
          and np.array_equal(j["S"]["BH_falcon"], e2["S"]["BH_reader"], equal_nan=True), "joined runs keep each reader's scores")

    ents = [x for s in (42, 0) for x in run_labels_seed(D, c, s, log=quiet, fracs=(0.01, 0.25, 1.0), repeats=2)]
    m = merge_labels(b, ents, 400)
    check("within" not in m["shares"]["0.01"] and m["shares"]["0.01"]["skipped"] == 4, "a share with too few mixed questions is skipped")
    check(m["shares"]["0.25"]["runs"] == 4 and m["shares"]["1"]["runs"] == 2, "repeats below 100%, one run at 100%")
    check(m["shares"]["1"]["BH_minus_B"]["ci90"][0] > 0 and m["shares"]["0.25"]["BH_minus_B"]["ci90"][0] > 0,
          "a planted signal shows at 25% and 100% of the labels")
    full = [x for x in ents if x["frac"] == 1.0 and x["seed"] == 42][0]
    check(np.allclose(full["S"]["B"][full["te"]], ref["S"]["B"][ref["te"]]), "at 100% of the labels B equals 99's B")

    te = ref["te"]
    bd = breakdown_cell(raw["y"], raw["pid"], raw["conf"][0], raw["conf"][1], np.arange(len(raw["y"])) % 5,
                        [(te, ref["S"]["B"], ref["S"]["BH"])], 400)
    want = 100 * (s99.within_auroc(ref["S"]["BH"][te], raw["y"][te], raw["pid"][te])
                  - s99.within_auroc(ref["S"]["B"][te], raw["y"][te], raw["pid"][te]))
    check(abs(bd["all"]["gain"] - want) < 1e-9, "breakdown's overall gain equals the within-question contrast")
    cue = [k for k in bd if k.startswith("cues")]
    check(abs(sum(bd[k]["share_of_pairs"] for k in cue) - 100) < 1e-9, "the cue strata partition the pairs")
    check(abs(sum(bd[k]["share_of_pairs"] * bd[k]["gain"] for k in cue) / 100 - want) < 1e-9, "their gains average to the overall gain")
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--exp", choices=sorted(RUN))
    p.add_argument("--part", type=int, default=None)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--breakdown", action="store_true")
    p.add_argument("--model_folder", choices=s99.MODELS)
    p.add_argument("--dataset", choices=s99.DATASETS)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--cross-dir", default=os.path.abspath(os.path.join(HERE, "..", "data-crossread")))
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    a = p.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.data_dir is None:
        import yaml
        a.data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    if a.breakdown:
        return breakdown(a.data_dir, a.out_dir)
    if not a.exp:
        p.error("--exp is required")
    if a.merge:
        merge(a.exp, a.out_dir)
        return three_readers(a.out_dir) if a.exp == "falcon" else None
    if a.part is None or not (a.model_folder and a.dataset):
        p.error("--part, --model_folder and --dataset are required")
    run_part(a.exp, a.model_folder, a.dataset, a.data_dir, a.cross_dir, a.out_dir, a.part, a.n_perm)


if __name__ == "__main__":
    main()
