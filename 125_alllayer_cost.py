"""All-block LOTUS peak-RAM and wall-clock cost profiler (Stokes CPU, zero GPU)."""
import argparse
import importlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np

inp = importlib.import_module("109_lotus_depth_inputs")
depth = importlib.import_module("110_lotus_depth_fit")
abl = importlib.import_module("123_alllayer_ablations")
s26, s43 = depth.s26, depth.s43
require = inp.require
OUT = Path("results/alllayer_cost")
CELLS = ("qt", "lt", "ft")


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2, 3)


def profile_cell(cell, seed=42, out_path=None):
    man = inp.source(cell)
    t_load0 = time.perf_counter()
    paths = inp.files(cell)
    disk_gb = sum(p.stat().st_size for p in paths) / 1024.0 ** 3
    raw = inp.read_features(paths, man)
    load_s = time.perf_counter() - t_load0
    rss_after_load = rss_gb()

    y, pid = man["label"], man["prompt_id"]
    tr, te = depth.split(man, seed)
    t_scale_fit = t_basis_fit = t_proj_tr = t_proj_te = 0.0
    n_params = n_macs = 0
    z_tr_parts, z_te_parts = [], []
    n_blocks = int(raw["core"].shape[1]) - 1
    width = int(raw["core"].shape[2])

    for j, (key, rl, rd) in enumerate(abl.SPECS):
        t0 = time.perf_counter()
        x = depth.scaled_stream(raw, key, tr)
        t_scale_fit += time.perf_counter() - t0
        p_ = x.shape[1]
        f_ = x.shape[2]
        n_params += p_ * rl + f_ * rd
        n_macs += p_ * f_ * rd + rl * p_ * rd

        t0 = time.perf_counter()
        ul, ud = s43.compute_ul_ud_randomized(x[tr], rl, rd, seed + j)
        t_basis_fit += time.perf_counter() - t0

        t0 = time.perf_counter()
        z_tr_parts.append(abl.project_chunked(x[tr], ul, ud))
        t_proj_tr += time.perf_counter() - t0

        t0 = time.perf_counter()
        z_te_parts.append(abl.project_chunked(x[te], ul, ud))
        t_proj_te += time.perf_counter() - t0
        del x, ul, ud

    z_tr = np.concatenate(z_tr_parts, axis=1)
    z_te = np.concatenate(z_te_parts, axis=1)
    t0 = time.perf_counter()
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(z_tr, y[tr])
    t_clf_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    prob = clf.predict_proba(z_te)[:, 1]
    t_clf_te = time.perf_counter() - t0

    m = abl.metrics(prob, y[te], pid[te])
    basis_mb_fp32 = round(n_params * 4 / 1024.0 ** 2, 2)
    stored_floats_per_ans = n_blocks * width * 3 + (n_blocks - 1) * width * 2
    payload = {
        "stage": "alllayer_cost",
        "cell": cell,
        "model_dataset": list(inp.names(cell)),
        "seed": seed,
        "n_blocks": n_blocks,
        "hidden_size": width,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "disk_gb_npz": round(disk_gb, 3),
        "stored_kb_per_answer_fp16": round(stored_floats_per_ans * 2 / 1024.0, 1),
        "basis_params": int(n_params),
        "basis_mb_fp32": basis_mb_fp32,
        "projection_macs_per_answer": int(n_macs),
        "load_seconds": round(load_s, 2),
        "offline_scaling_seconds": round(t_scale_fit, 2),
        "offline_basis_fit_seconds": round(t_basis_fit, 2),
        "offline_project_train_seconds": round(t_proj_tr, 2),
        "offline_classifier_fit_seconds": round(t_clf_fit, 2),
        "offline_total_seconds": round(t_scale_fit + t_basis_fit + t_proj_tr + t_clf_fit, 2),
        "per_answer_project_ms": round(1000.0 * t_proj_te / len(te), 4),
        "per_answer_clf_ms": round(1000.0 * t_clf_te / len(te), 4),
        "per_answer_total_ms": round(1000.0 * (t_proj_te + t_clf_te) / len(te), 4),
        "peak_rss_gb_after_load": rss_after_load,
        "peak_rss_gb_process": rss_gb(),
        "test_metrics": m,
    }
    abl.atomic_json(out_path or (OUT / f"cost_{cell}.json"), payload)
    print(json.dumps(payload, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", choices=CELLS, required=True)
    args = ap.parse_args()
    profile_cell(args.cell)


if __name__ == "__main__":
    main()
