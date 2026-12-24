"""Matched 5% and 10% label-scarcity sweep for 24-config ACT-ViT(s) vs all-block LOTUS.

Uses the exact outer question splits and nested question subsets from 123_alllayer_ablations.py
so both detectors train/select strictly within the identical subset_prompt_ids. Reads existing
actvit-check (qt,qy,lt,ly) and actvit-ext (ft,fy) states.npy read-only.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

p = importlib.import_module("112_actvit_protocol")
search = importlib.import_module("113_actvit_search")
abl = importlib.import_module("123_alllayer_ablations")
require = p.require

CORE_CELLS = ("qt", "qy", "lt", "ly", "ft", "fy")
FRACS = (0.05, 0.10)
OUT = Path("results/actvit_scarcity")
STATE_ROOTS = {
    "qt": Path("../actvit-check/results/actvit_matched"),
    "qy": Path("../actvit-check/results/actvit_matched"),
    "lt": Path("../actvit-check/results/actvit_matched"),
    "ly": Path("../actvit-check/results/actvit_matched"),
    "ft": Path("../actvit-ext/results/actvit_matched"),
    "fy": Path("../actvit-ext/results/actvit_matched"),
}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        tmp = f.name
    os.replace(tmp, path)


def subset_rows(tr_full, y, pid, seed, cell, frac):
    """Exact replica of 123_alllayer_ablations.run_scarcity subset selection."""
    order = abl.nested_question_order(tr_full, pid, seed, cell)
    n_q = len(order) if frac >= 1.0 else max(2, int(round(frac * len(order))))
    chosen = order[:n_q]
    if len(np.unique(y[np.isin(pid, chosen)])) < 2:
        extra = n_q
        while extra < len(order) and len(np.unique(y[np.isin(pid, order[:extra])])) < 2:
            extra += 1
        chosen = order[:extra]
    rows = tr_full[np.isin(pid[tr_full], chosen)]
    return rows, np.sort(chosen)


def split_fit_val(chosen_q, sub_rows, y, pid, seed, frac):
    """80/20 question split inside subset_prompt_ids ensuring valid fit & val sets."""
    rng = np.random.default_rng(int(hashlib.sha256(f"val:{seed}:{frac:.2f}".encode()).hexdigest()[:8], 16))
    n_val = max(2, int(round(0.2 * len(chosen_q))))
    n_val = min(n_val, len(chosen_q) - 2)
    require(n_val >= 2, "subset too small for grouped fit/val split")

    def has_mixed(rows):
        p_ = pid[rows]
        y_ = y[rows]
        return np.intersect1d(p_[y_ == 0], p_[y_ == 1]).size > 0

    best_pooled = None
    for _ in range(200):
        perm = rng.permutation(chosen_q)
        vq, fq = perm[:n_val], perm[n_val:]
        va = sub_rows[np.isin(pid[sub_rows], vq)]
        fi = sub_rows[np.isin(pid[sub_rows], fq)]
        if len(np.unique(y[fi])) < 2 or len(np.unique(y[va])) < 2:
            continue
        if best_pooled is None:
            best_pooled = (fi, va, False)
        if has_mixed(va):
            return fi, va, True
    if best_pooled is not None:
        return best_pooled
    raise ValueError("could not find a 2-class grouped fit/val split inside subset")


def load_readonly_states(cell, man):
    root = STATE_ROOTS[cell]
    state_path = root / cell / "states.npy"
    info_path = root / cell / "states.json"
    require(state_path.exists() and info_path.exists(), f"missing states for {cell} under {root}")
    info = json.loads(info_path.read_text())
    require(info["seq"] == man["sha"] and info["cell"] == cell, f"states provenance mismatch for {cell}")
    offsets = p.project(man)
    arr = np.load(state_path, mmap_mode="r")
    require(arr.shape == (int(offsets[-1]), p.L, p.model_width(cell)) and arr.dtype == np.float16,
            "unexpected states.npy shape/dtype")
    values = torch.from_numpy(np.array(arr, copy=True))
    return values, offsets, info


def fit_subset(cell, seed, frac, batches, man, scarcity_ref=None):
    y, pid = man["label"].astype(int), man["prompt_id"].astype(int)
    tr_full, te = p.depth.split(man, seed)
    sub_rows, chosen_q = subset_rows(tr_full, y, pid, seed, cell, frac)
    sha16 = abl.sha_ints(chosen_q)
    if scarcity_ref is not None:
        ref_ids = scarcity_ref["subset_prompt_ids"][str(seed)][f"{frac:.2f}"]
        require(sorted(int(q) for q in chosen_q) == sorted(int(q) for q in ref_ids),
                f"subset mismatch vs 123_alllayer_ablations for {cell}/{seed}/{frac:.2f}")
    fit_rows, val_rows, has_mix = split_fit_val(chosen_q, sub_rows, y, pid, seed, frac)
    require(not np.intersect1d(pid[sub_rows], pid[te]).size, "subset/test leak")
    require(not np.intersect1d(pid[fit_rows], pid[val_rows]).size, "fit/val leak")

    labels = y.copy()
    labels[te] = -1
    pairs = search.validation_pairs(labels[val_rows], pid[val_rows]) if has_mix else None
    criteria = ("pooled", "within") if has_mix else ("pooled",)

    history, best_states = [], {}
    for idx, config in enumerate(p.grid()):
        records, states = [], []
        for init_seed in p.SEEDS:
            torch.manual_seed(init_seed)
            search.set_seed(init_seed)
            loader = DataLoader(np.arange(len(fit_rows)), batch_size=p.BATCH, shuffle=True)
            val_loader = DataLoader(val_rows, batch_size=p.BATCH, shuffle=False)
            model = search.make_model(config, batches.device)
            opt, sched = search.build_optimizer(model, config["weight_decay"], p.EPOCHS * len(loader))
            correct = torch.as_tensor(1 - labels[fit_rows], dtype=torch.float32, device=batches.device)
            best, snap_map = {}, {}
            for ep in range(1, p.EPOCHS + 1):
                model.train()
                for ids in loader:
                    search.train_batch(model, batches.get(fit_rows[ids.numpy()]), correct[ids], opt, sched)
                prob = search.predict(model, batches, val_loader)
                scores_ep = {"pooled": float(roc_auc_score(1 - labels[val_rows], prob))}
                if has_mix:
                    diff = prob[pairs[0]] - prob[pairs[1]]
                    scores_ep["within"] = float(np.mean((diff > 0) + 0.5 * (diff == 0)))
                snapshot = None
                for name, auc in scores_ep.items():
                    if name not in best or auc > best[name]["val_auc"]:
                        best[name] = dict(epoch=ep, val_auc=auc)
                        if snapshot is None:
                            snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        snap_map[name] = snapshot
            records.append(dict(seed=init_seed, **best))
            states.append(snap_map)
        history.append(dict(config=config, runs=records))
        for name in criteria:
            maxima = [max(r[name]["val_auc"] for r in h["runs"]) for h in history]
            if idx == int(np.argmax(maxima)):
                best_states[name] = [run[name] for run in states]
        del states

    best_idx = {name: int(np.argmax([max(r[name]["val_auc"] for r in h["runs"]) for h in history]))
                for name in criteria}
    te_loader = DataLoader(te, batch_size=p.BATCH, shuffle=False)
    out_metrics = {}
    for name in criteria:
        model = search.make_model(history[best_idx[name]]["config"], batches.device)
        seed_m = []
        for state in best_states[name]:
            model.load_state_dict(state)
            risk = 1.0 - search.predict(model, batches, te_loader)
            seed_m.append(abl.metrics(risk, y[te], pid[te]))
        out_metrics[name] = abl.summarize_records(seed_m)
        out_metrics[name]["selected_config"] = history[best_idx[name]]["config"]
        del model
    # If val lacked mixed pairs, record pooled-selected metrics as the within fallback explicitly.
    return dict(
        cell=cell, seed=seed, frac=frac, subset_sha16=sha16,
        n_subset_questions=int(len(chosen_q)), n_subset_answers=int(len(sub_rows)),
        n_fit_questions=int(len(np.unique(pid[fit_rows]))),
        n_val_questions=int(len(np.unique(pid[val_rows]))),
        val_has_mixed=bool(has_mix),
        criteria=out_metrics,
    )


def run_cell(cell, fracs=FRACS, scarcity_dir=Path("../stokes-alllayers/results/alllayer_ablations/scarcity")):
    require(cell in CORE_CELLS, "unsupported cell")
    man = p.inp.source(cell)
    values, offsets, info = load_readonly_states(cell, man)
    batches = search.Batches(values, offsets, cell, "cuda")
    ref_path = scarcity_dir / f"{cell}.json"
    scarcity_ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
    print(f"[{cell}] loaded read-only states {tuple(values.shape)} | scarcity_ref={'YES' if scarcity_ref else 'NO'}",
          flush=True)
    t0 = time.monotonic()
    records = {f"{f:.2f}": [] for f in fracs}
    for frac in fracs:
        for seed in p.depth.SEEDS:
            ts = time.monotonic()
            rec = fit_subset(cell, seed, frac, batches, man, scarcity_ref=scarcity_ref)
            rec["seconds"] = round(time.monotonic() - ts, 1)
            records[f"{frac:.2f}"].append(rec)
            pm = rec["criteria"]["pooled"]
            wm = rec["criteria"].get("within", pm)
            print(f"[{cell}] frac={frac:.2f} seed={seed} nq={rec['n_subset_questions']} mix={rec['val_has_mixed']} "
                  f"pooled_sel={pm['pooled_auroc_mean']:.4f}/{pm['within_prompt_auroc_mean']:.4f} "
                  f"within_sel={wm['pooled_auroc_mean']:.4f}/{wm['within_prompt_auroc_mean']:.4f} "
                  f"({rec['seconds']}s)", flush=True)
    summary = {}
    for fk, recs in records.items():
        summary[fk] = {}
        for crit in ("pooled", "within"):
            vals_p = [r["criteria"][crit]["pooled_auroc_mean"] for r in recs if crit in r["criteria"]]
            vals_w = [r["criteria"][crit]["within_prompt_auroc_mean"] for r in recs if crit in r["criteria"]]
            vals_fc = [r["criteria"][crit]["first_choice_mixed_mean"] for r in recs if crit in r["criteria"]]
            summary[fk][crit] = {
                "n_seeds": len(vals_p),
                "pooled_mean": None if not vals_p else float(np.mean(vals_p)),
                "within_mean": None if not vals_w else float(np.mean(vals_w)),
                "mixed_top1_mean": None if not vals_fc else float(np.mean(vals_fc)),
            }
    payload = dict(
        stage="actvit_scarcity", cell=cell, model_dataset=list(p.inp.names(cell)),
        fracs=list(fracs), seeds=list(p.depth.SEEDS),
        verified_against_scarcity_json=scarcity_ref is not None,
        source_states=str(STATE_ROOTS[cell] / cell / "states.npy"),
        source_seq_sha=info["seq"],
        per_seed=records, summary=summary,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )
    atomic_json(OUT / f"{cell}.json", payload)
    print(f"[{cell}] DONE in {payload['elapsed_seconds']}s -> {OUT / (cell + '.json')}", flush=True)


def self_test():
    rng = np.random.default_rng(0)
    nq, kb = 40, 10
    pid = np.repeat(np.arange(nq), kb)
    y = rng.integers(0, 2, size=nq * kb)
    tr = np.arange(300)
    rows, chosen = subset_rows(tr, y, pid, 42, "qt", 0.10)
    assert len(chosen) == 3 and len(rows) == 30
    fi, va, mix = split_fit_val(chosen, rows, y, pid, 42, 0.10) if len(chosen) >= 4 else (None, None, None)
    rows2, chosen2 = subset_rows(tr, y, pid, 42, "qt", 0.25)
    assert set(chosen) <= set(chosen2)
    fi2, va2, mix2 = split_fit_val(chosen2, rows2, y, pid, 42, 0.25)
    assert not np.intersect1d(pid[fi2], pid[va2]).size
    print(f"[PASS] 124_actvit_scarcity self-test (subset nested {len(chosen)}<={len(chosen2)}, val_mixed={mix2})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["fit", "self-test"])
    ap.add_argument("--cell", choices=CORE_CELLS)
    ap.add_argument("--fracs", default="0.05,0.10")
    args = ap.parse_args()
    if args.mode == "self-test":
        self_test()
    else:
        require(args.cell, "--cell required")
        fracs = tuple(float(x) for x in args.fracs.split(",") if x.strip())
        run_cell(args.cell, fracs=fracs)


if __name__ == "__main__":
    main()
