"""Package C (reduced E1-2): recover 896-dim archived controls + run one no-Tucker depth-avg control.

Modes:
  --recover-only    Local read-only: extracts all 9x5=45 archived 896-dim all-block scores
                    (all_lotus_896_rf, all_pca_896_rf, all_lotus_896_lr, all_pca_896_lr)
                    from results_dec24/ref_splits/, verifies against
                    research_notes/lotus-acl-2026-12-21/within_prompt.csv, writes summary.
  --cell <c> --seed <s0>
                    Stokes CPU: computes the single no-Tucker depth-averaged control on exact
                    original full-span outer splits: same 3 streams (core, static, velocity),
                    training-only robust preprocessing computed layer-by-layer (low peak RAM,
                    mathematically identical to scaled_stream.mean(axis=1)), averaged over the
                    block axis and concatenated (width 5D: 17920 Q, 20480 L, 15360 F). Fits:
                      - avg_rf (fixed 200-tree balanced RF)
                      - avg_lr (grouped 3-fold tuned balanced LR over s99.H_GRID, scaling fit
                        inside every inner fold complement Rk and outer tr)
  --summarize       Combines recovered 896-dim arms + completed avg_rf/avg_lr via 3,000-resample
                    paired question bootstrap.
  --self-test       Checks layer-by-layer mean matches scaled_stream.mean(axis=1) to 1e-5.
"""
import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

inp = importlib.import_module("109_lotus_depth_inputs")
depth = importlib.import_module("110_lotus_depth_fit")
s99 = importlib.import_module("99_incremental_value")
require = inp.require

CELLS = ("qt", "qy", "lt", "ly", "ft", "fy", "qn", "ln", "fn")
SEEDS = (42, 0, 1, 2, 3)
BOOT = 3000
N_QUESTIONS = {"t": 817, "y": 440, "n": 3610}
MODEL_CSV = {
    "q": "Qwen2.5-7B-Instruct",
    "l": "LLaMA-3.1-8B Base",
    "f": "Falcon-H1-7B Base",
}
DS_CSV = {"t": "TruthfulQA", "y": "TyDiQA-GP", "n": "NQ-Open"}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def depth_avg_features(raw, fit_rows):
    """Layer-by-layer robust scaling + block-axis mean (identical to scaled_stream.mean(1)).
    Keeps peak memory O(N * 2D) instead of O(N * P * 2D)."""
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    blocks = []
    for key, _, _ in depth.SPEC:
        parts = inp.pool.ARRAYS[key]
        n, h, d = raw[parts[0]].shape
        acc = np.zeros((n, d * len(parts)), dtype=np.float64)
        for j in range(1, h):
            x = np.concatenate([raw[k][:, j:j + 1] for k in parts], axis=2).astype(np.float32)
            scaled = depth.s43.robust_scale_3d(x, fit_rows)[:, 0]
            acc += scaled
            del x, scaled
        mean_arr = (acc / float(h - 1)).astype(np.float32)
        require(np.isfinite(mean_arr).all(), f"nonfinite depth-avg {key}")
        blocks.append(mean_arr)
        del acc
    out = np.concatenate(blocks, axis=1)
    return out


def recover_only(args):
    ws = Path(args.workspace)
    ref_root = ws / "results_dec24/ref_splits"
    csv_path = ws / "research_notes/lotus-acl-2026-12-21/within_prompt.csv"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_ref = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["features"] == "896" and row["dataset"] in DS_CSV.values():
                csv_ref[(row["dataset"], row["model"], row["classifier"])] = (
                    float(row["all_lotus"]), float(row["all_pca"])
                )

    arms = ("all_lotus_896_rf", "all_pca_896_rf", "all_lotus_896_lr", "all_pca_896_lr")
    per_cell = {}
    max_csv_diff = 0.0
    for cell in CELLS:
        scores = {a: [] for a in arms}
        for seed in SEEDS:
            rp = ref_root / cell / f"split_{seed}.npz"
            with np.load(rp, allow_pickle=False) as z:
                y, pid = z["label"], z["prompt_id"]
                for a in arms:
                    scores[a].append(100.0 * s99.within_auroc(z[a], y, pid))
        per_cell[cell] = {a: float(np.mean(scores[a])) for a in arms}
        for clf, rf_lr in (("Random forest", "rf"), ("Logistic regression", "lr")):
            ref_l, ref_p = csv_ref[(DS_CSV[cell[1]], MODEL_CSV[cell[0]], clf)]
            dl = abs(per_cell[cell][f"all_lotus_896_{rf_lr}"] - ref_l)
            dp = abs(per_cell[cell][f"all_pca_896_{rf_lr}"] - ref_p)
            max_csv_diff = max(max_csv_diff, dl, dp)
            require(dl < 1e-4 and dp < 1e-4, f"CSV mismatch {cell}/{clf}: {dl}, {dp}")
        print(f"[{cell}] verified 896-dim vs within_prompt.csv | "
              f"T+RF={per_cell[cell]['all_lotus_896_rf']:.2f} P+RF={per_cell[cell]['all_pca_896_rf']:.2f} "
              f"T+LR={per_cell[cell]['all_lotus_896_lr']:.2f} P+LR={per_cell[cell]['all_pca_896_lr']:.2f}")

    means9 = {a: float(np.mean([per_cell[c][a] for c in CELLS])) for a in arms}
    atomic_json(out_dir / "e12_recovered_896.json", {
        "max_diff_vs_csv": max_csv_diff,
        "per_cell": per_cell,
        "mean_9cell": means9,
    })
    print("9-cell means:", {k: round(v, 2) for k, v in means9.items()}, f"max_csv_diff={max_csv_diff:.2e}")


def run_cell_seed(args):
    cell, seed = args.cell, args.seed
    out_dir = Path(args.out_dir) / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_npz = out_dir / f"e12_avg_{cell}_seed{seed}.npz"
    dst_json = out_dir / f"e12_avg_{cell}_seed{seed}.json"
    require(not dst_json.exists() or args.overwrite, f"{dst_json} exists")

    t0 = time.monotonic()
    man = inp.source(cell)
    tr, te = depth.split(man, seed)
    y, pid = man["label"].astype(int), man["prompt_id"].astype(int)
    folds = s99.grouped_folds(pid[tr])
    ledger = s99.Ledger()
    ledger.record("outer_split", pid[tr], pid[te])

    files = inp.files(cell)
    initial_stamps = inp.stamps(files)
    raw = inp.read_features(files, man)
    print(f"[E1-2 avg {cell}/s{seed}] loaded {raw['core'].shape} tr={len(tr)} te={len(te)}", flush=True)

    parts = {}
    t_feat = time.monotonic()
    for k, (a, b) in [("tr", (tr, te))] + [(i, (tr[f], tr[v])) for i, (f, v) in enumerate(folds)]:
        ledger.record(f"depth_avg_scale_{k}", pid[a], pid[b])
        parts[k] = depth_avg_features(raw, a)
    del raw
    require(inp.stamps(files) == initial_stamps, "feature inputs mutated during run")
    width = int(parts["tr"].shape[1])
    print(f"  depth-avg features width={width} built (4 folds) in {time.monotonic()-t_feat:.1f}s", flush=True)

    # Fixed 200-tree balanced RF
    t_rf = time.monotonic()
    s_rf = depth.s26.fit_eval("RF", parts["tr"][tr], y[tr], parts["tr"][te], seed)
    rf_secs = round(time.monotonic() - t_rf, 1)

    # Grouped-tuned balanced LR (scaling inside every inner fold complement Rk & outer tr)
    t_lr = time.monotonic()
    with threadpool_limits(limits=1, user_api="blas"):
        lr_res = s99.run_h_alone(parts, y, pid, tr, te, folds, seed, ledger, grid=s99.H_GRID)
    s_lr = lr_res.pop("s")[te]
    lr_secs = round(time.monotonic() - t_lr, 1)
    del parts

    m_rf = {"within": float(s99.within_auroc(s_rf, y[te], pid[te])),
            "pooled": float(s99.pooled_auroc(s_rf, y[te])),
            "mixed_top1": float(s99.top1_stats(s_rf, y[te], pid[te])[1].mean())}
    m_lr = {"within": float(s99.within_auroc(s_lr, y[te], pid[te])),
            "pooled": float(s99.pooled_auroc(s_lr, y[te])),
            "mixed_top1": float(s99.top1_stats(s_lr, y[te], pid[te])[1].mean())}
    print(f"  DONE width={width} avg_rf={100*m_rf['within']:.2f} ({rf_secs}s) "
          f"avg_lr(C={lr_res['C']})={100*m_lr['within']:.2f} ({lr_secs}s) total={time.monotonic()-t0:.1f}s", flush=True)

    np.savez(
        dst_npz,
        row=te.astype(np.int64),
        prompt_id=pid[te].astype(np.int64),
        beam=man["beam"][te].astype(np.int64),
        label=y[te].astype(np.int64),
        key=man["key"][te],
        avg_rf=s_rf.astype(np.float64),
        avg_lr=s_lr.astype(np.float64),
    )
    atomic_json(dst_json, {
        "stage": "E1-2_notucker_depth_avg",
        "cell": cell,
        "seed": int(seed),
        "feature_width": width,
        "seq_sha256": man["sha"],
        "feature_inputs": initial_stamps,
        "script_sha256": inp.sc.SHA(Path(__file__)),
        "preds_sha256": inp.sc.SHA(dst_npz),
        "ledger_checks": ledger.n,
        "lr_params": lr_res,
        "metrics": {"avg_rf": m_rf, "avg_lr": m_lr},
        "rf_seconds": rf_secs,
        "lr_seconds": lr_secs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    })


def summarize(args):
    root = Path(args.out_dir)
    ref_root = Path(args.ref_root)
    cells = [c for c in CELLS if all((root / c / f"e12_avg_{c}_seed{s}.npz").exists() for s in SEEDS)]
    require(len(cells) > 0, f"no completed E1-2 cells under {root}")
    weights = {}
    for ds, n in N_QUESTIONS.items():
        rng = np.random.default_rng(20261222 + ord(ds))
        weights[ds] = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, BOOT)])

    per_cell_draws = {}
    widths = {}
    for cell in cells:
        w = weights[cell[1]]
        s_draws = []
        for seed in SEEDS:
            j = json.loads((root / cell / f"e12_avg_{cell}_seed{seed}.json").read_text())
            widths[cell] = j["feature_width"]
            with np.load(root / cell / f"e12_avg_{cell}_seed{seed}.npz", allow_pickle=False) as za, \
                 np.load(ref_root / cell / f"split_{seed}.npz", allow_pickle=False) as zr:
                for col in ("row", "prompt_id", "beam", "label", "key"):
                    require(np.array_equal(za[col], zr[col]), f"row mismatch {cell}/{seed}/{col}")
                y, pid = zr["label"], zr["prompt_id"]
                arms = {
                    "tucker_rf": zr["all_lotus_896_rf"],
                    "pca_rf": zr["all_pca_896_rf"],
                    "tucker_lr": zr["all_lotus_896_lr"],
                    "pca_lr": zr["all_pca_896_lr"],
                    "avg_rf": za["avg_rf"],
                    "avg_lr": za["avg_lr"],
                }
                sd = {}
                for k, arr in arms.items():
                    q, wins, pairs = s99.question_stats(arr, y, pid)
                    tids, cred_m, _ = s99.top1_stats(arr, y, pid)
                    require(np.array_equal(q, tids), "id mismatch")
                    c_m = w[:, q].astype(np.float64)
                    sd[k] = {
                        "within": (c_m @ wins) / (c_m @ pairs),
                        "mixed_top1": (c_m @ cred_m) / c_m.sum(axis=1),
                    }
                s_draws.append(sd)
        per_cell_draws[cell] = {
            k: {m: np.mean([d[k][m] for d in s_draws], axis=0) for m in ("within", "mixed_top1")}
            for k in s_draws[0]
        }

    def agg(subset):
        out = {}
        for m in ("within", "mixed_top1"):
            dmap = {k: 100.0 * np.mean([per_cell_draws[c][k][m] for c in subset], axis=0)
                    for k in per_cell_draws[subset[0]]}
            out[m] = {k: {"points": float(v[0]), "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist()}
                      for k, v in dmap.items()}
            for a in ("pca_rf", "tucker_lr", "pca_lr", "avg_rf", "avg_lr"):
                dv = dmap["tucker_rf"] - dmap[a]
                out[m][f"tucker_rf_minus_{a}"] = {"points": float(dv[0]), "ci95": np.quantile(dv[1:], [0.025, 0.975]).tolist()}
        return out

    tables = {c: agg((c,)) for c in cells}
    if len(cells) == 9:
        tables["all_9"] = agg(cells)
    missing = [c for c in CELLS if c not in cells]
    atomic_json(root / "e12_summary.json", {
        "completed_cells": cells,
        "missing_cells": missing,
        "widths": widths,
        "tables": tables,
    })
    lines = ["# E1-2 Summary: All-Block 896-dim Controls vs Depth-Averaged No-Tucker Control", "",
             "| Cell | Width | T+RF | P+RF | T+LR | P+LR | Avg+RF | Avg+LR | T+RF - Avg+RF | T+RF - Avg+LR |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(d): return f"{d['points']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
    for k in cells + (["all_9"] if "all_9" in tables else []):
        tw = tables[k]["within"]
        w_s = str(widths[k]) if k in widths else "5D"
        lines.append(f"| {k} | {w_s} | {tw['tucker_rf']['points']:.2f} | {tw['pca_rf']['points']:.2f} | "
                     f"{tw['tucker_lr']['points']:.2f} | {tw['pca_lr']['points']:.2f} | "
                     f"{tw['avg_rf']['points']:.2f} | {tw['avg_lr']['points']:.2f} | "
                     f"{fmt(tw['tucker_rf_minus_avg_rf'])} | {fmt(tw['tucker_rf_minus_avg_lr'])} |")
    (root / "e12_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def self_test():
    rng = np.random.default_rng(13)
    raw = {
        "core": rng.normal(size=(40, 10, 16)).astype(np.float16),
        "q95": rng.normal(size=(40, 10, 16)).astype(np.float16),
        "q05": rng.normal(size=(40, 10, 16)).astype(np.float16),
        "v95": rng.normal(size=(40, 9, 16)).astype(np.float16),
        "v05": rng.normal(size=(40, 9, 16)).astype(np.float16),
    }
    fit = np.arange(25)
    got = depth_avg_features(raw, fit)
    ref = np.concatenate([depth.scaled_stream(raw, k, fit).mean(axis=1) for k, _, _ in depth.SPEC], axis=1)
    assert got.shape == (40, 80) and np.allclose(got, ref, atol=1e-5, rtol=1e-5), f"max diff {np.abs(got-ref).max()}"
    print("129_e12_notucker_control self-test PASS (max diff %.2e)" % float(np.abs(got - ref).max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--recover-only", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--cell", choices=CELLS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--workspace", default="/home/devan/Hallucination-Detection")
    ap.add_argument("--ref-root", default="../results_dec24/ref_splits")
    ap.add_argument("--out-dir", default="../results_dec26_mandatory/package_c")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.recover_only:
        recover_only(args)
    elif args.summarize:
        summarize(args)
    else:
        require(args.seed is not None, "--seed required with --cell")
        run_cell_seed(args)
