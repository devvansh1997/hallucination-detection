"""Package D (E0-4 audit & E1-4 fit-subset/span-matched scarcity refits for all-block LOTUS).

Modes:
  --audit-only      Local read-only E0-4: reproduces results_dec25/{lotus,actvit}_scarcity,
                    reconstructs exact subset/fit/val IDs via executed 124_actvit_scarcity.py
                    functions, verifies SHA/counts/disjointness/mixed val counts, and writes
                    e04_scarcity_audit.json/.md.
  --cell <c>        Stokes CPU E1-4: loads matched.npz (+ states.json provenance) from
                    actvit-check / actvit-ext, refits scaling + Tucker-2 + fixed 200-tree
                    balanced RF strictly on ACT's exact fit_rows (zero-span preserved), scores
                    unchanged outer test, saves per-answer predictions & summary JSON.
  --self-test       Synthetic unit checks for subset parity, disjointness, zero-span, ties.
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

p = importlib.import_module("112_actvit_protocol")
abl = importlib.import_module("123_alllayer_ablations")
scarc = importlib.import_module("124_actvit_scarcity")
s99 = importlib.import_module("99_incremental_value")
depth, inp, require = p.depth, p.inp, p.require

CORE_CELLS = ("qt", "qy", "lt", "ly", "ft", "fy")
FRACS = (0.05, 0.10)
MATCHED_ROOTS = {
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
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def count_mixed_q(y, pid):
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    p0 = pid[y == 0]
    p1 = pid[y == 1]
    return int(np.intersect1d(p0, p1).size)


def metrics_both_ties(scores, y, pid):
    """Return both first-minimum top1 (matching archived ACT scarcity JSONs) and
    standard tied-minimum top1 (matching Table 1/2), plus pooled and within AUROC."""
    m_first = abl.metrics(scores, y, pid)
    _, cred_tie, n_ties = s99.top1_stats(scores, y, pid)
    out = dict(m_first)
    out["first_choice_mixed_tiedmin"] = None if len(cred_tie) == 0 else float(cred_tie.mean())
    out["top1_ties"] = int(n_ties)
    return out


def project_all_block(raw, fit_rows, seed):
    """Original all-block LOTUS scaling and Tucker-2 projection on fit_rows only."""
    parts = []
    for j, (key, rl, rd) in enumerate(depth.SPEC):
        x = depth.scaled_stream(raw, key, fit_rows)
        ul, ud = depth.s43.compute_ul_ud_randomized(x[fit_rows], rl, rd, seed + j)
        core = np.concatenate([depth.s26.project_core(x[i:i + 256], ul, ud)
                               for i in range(0, len(x), 256)])
        parts.append(core.reshape(len(x), rl * rd))
        del x, ul, ud
    z = np.concatenate(parts, axis=1)
    require(z.shape[1] == 896 and np.isfinite(z).all(), "invalid 896-dim projection")
    return z


def audit_only(args):
    ws = Path(args.workspace)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lotus_dir = ws / "results_dec25/lotus_scarcity"
    act_dir = ws / "results_dec25/actvit_scarcity"

    records = {}
    summary = {}
    for cell in CORE_CELLS:
        man = inp.source(cell, data=data_dir)
        y, pid = man["label"].astype(int), man["prompt_id"].astype(int)
        lt = json.loads((lotus_dir / f"{cell}.json").read_text())
        av = json.loads((act_dir / f"{cell}.json").read_text())
        cell_recs = []
        for frac in FRACS:
            fk = f"{frac:.2f}"
            am = {r["seed"]: r for r in av["per_seed"][fk]}
            lm = {r["seed"]: r for r in lt["per_seed"][fk]}
            for seed in depth.SEEDS:
                tr_full, te = depth.split(man, seed)
                sub_rows, chosen_q = scarc.subset_rows(tr_full, y, pid, seed, cell, frac)
                sha16 = abl.sha_ints(chosen_q)
                ref_ids = lt["subset_prompt_ids"][str(seed)][fk]
                require(sorted(int(q) for q in chosen_q) == sorted(int(q) for q in ref_ids),
                        f"subset id mismatch {cell}/{seed}/{fk}")
                require(sha16 == am[seed]["subset_sha16"] == lm[seed]["subset_sha16"],
                        f"sha mismatch {cell}/{seed}/{fk}")
                fit_rows, val_rows, has_mix = scarc.split_fit_val(chosen_q, sub_rows, y, pid, seed, frac)
                fq = np.sort(np.unique(pid[fit_rows]))
                vq = np.sort(np.unique(pid[val_rows]))
                require(len(fq) == am[seed]["n_fit_questions"] and len(vq) == am[seed]["n_val_questions"],
                        f"fit/val count mismatch {cell}/{seed}/{fk}")
                require(bool(has_mix) == bool(am[seed]["val_has_mixed"]), f"val_has_mixed mismatch {cell}/{seed}/{fk}")
                require(not np.intersect1d(fq, vq).size and not np.intersect1d(pid[sub_rows], pid[te]).size,
                        f"leakage {cell}/{seed}/{fk}")
                require(np.array_equal(np.sort(np.concatenate([fit_rows, val_rows])), np.sort(sub_rows)),
                        f"fit+val != sub_rows {cell}/{seed}/{fk}")
                wm = am[seed]["criteria"]["within"]
                pm = am[seed]["criteria"]["pooled"]
                cell_recs.append({
                    "cell": cell, "seed": int(seed), "frac": float(frac),
                    "id_provenance": "reconstructed_from_124_actvit_scarcity",
                    "subset_sha16": sha16,
                    "subset_q": [int(q) for q in chosen_q],
                    "fit_q": [int(q) for q in fq],
                    "val_q": [int(q) for q in vq],
                    "n_subset_q": int(len(chosen_q)),
                    "n_fit_q": int(len(fq)),
                    "n_val_q": int(len(vq)),
                    "n_subset_answers": int(len(sub_rows)),
                    "n_fit_answers": int(len(fit_rows)),
                    "n_val_answers": int(len(val_rows)),
                    "n_mixed_subset_q": count_mixed_q(y[sub_rows], pid[sub_rows]),
                    "n_mixed_fit_q": count_mixed_q(y[fit_rows], pid[fit_rows]),
                    "n_mixed_val_q": count_mixed_q(y[val_rows], pid[val_rows]),
                    "val_has_mixed": bool(has_mix),
                    "act_within_selected_config": wm.get("selected_config"),
                    "act_within_sel_within": 100.0 * wm["within_prompt_auroc_mean"],
                    "act_within_sel_pooled": 100.0 * wm["pooled_auroc_mean"],
                    "act_within_sel_top1_firstmin": 100.0 * wm["first_choice_mixed_mean"],
                    "act_pooled_sel_within": 100.0 * pm["within_prompt_auroc_mean"],
                    "lotus_full_nq_within": 100.0 * lm[seed]["within_prompt_auroc"],
                    "lotus_full_nq_pooled": 100.0 * lm[seed]["pooled_auroc"],
                    "lotus_full_nq_top1_firstmin": 100.0 * lm[seed]["first_choice_mixed"],
                })
        records[cell] = cell_recs
        summary[cell] = {}
        for fk in ("0.05", "0.10"):
            rs = [r for r in cell_recs if f"{r['frac']:.2f}" == fk]
            summary[cell][fk] = {
                "n_subset_q": rs[0]["n_subset_q"],
                "n_fit_q": rs[0]["n_fit_q"],
                "n_val_q": rs[0]["n_val_q"],
                "mixed_val_q_range": [min(r["n_mixed_val_q"] for r in rs), max(r["n_mixed_val_q"] for r in rs)],
                "mixed_fit_q_range": [min(r["n_mixed_fit_q"] for r in rs), max(r["n_mixed_fit_q"] for r in rs)],
                "lotus_full_nq_within": float(np.mean([r["lotus_full_nq_within"] for r in rs])),
                "act_within_sel_within": float(np.mean([r["act_within_sel_within"] for r in rs])),
                "delta_full_nq_within": float(np.mean([r["lotus_full_nq_within"] - r["act_within_sel_within"] for r in rs])),
                "lotus_full_nq_top1_firstmin": float(np.mean([r["lotus_full_nq_top1_firstmin"] for r in rs])),
                "act_within_sel_top1_firstmin": float(np.mean([r["act_within_sel_top1_firstmin"] for r in rs])),
            }
        print(f"[{cell}] E0-4 verified 10/10 runs | 5%: n={summary[cell]['0.05']['n_subset_q']} "
              f"(fit={summary[cell]['0.05']['n_fit_q']}, val={summary[cell]['0.05']['n_val_q']}, "
              f"mix_val={summary[cell]['0.05']['mixed_val_q_range']}) | "
              f"10%: n={summary[cell]['0.10']['n_subset_q']} "
              f"(fit={summary[cell]['0.10']['n_fit_q']}, val={summary[cell]['0.10']['n_val_q']}, "
              f"mix_val={summary[cell]['0.10']['mixed_val_q_range']})", flush=True)

    atomic_json(out_dir / "e04_scarcity_audit.json", {
        "package": "E0-4 (read-only audit + reconstructed fit/val IDs)",
        "note": "fit_q and val_q are reconstructed via 124_actvit_scarcity.split_fit_val (not saved independently by 124).",
        "summary": summary,
        "records": records,
    })

    lines = ["# E0-4 Scarcity Audit (Reconstructed Fit/Val Counts & Archived Parity)", "",
             "| Cell | Frac | n_sub | n_fit | n_val | mix_fit (range) | mix_val (range) | LOTUS full-n_q | ACT within-sel | Delta |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fk in ("0.05", "0.10"):
        lw, aw = [], []
        for c in CORE_CELLS:
            s = summary[c][fk]
            lw.append(s["lotus_full_nq_within"]); aw.append(s["act_within_sel_within"])
            lines.append(f"| {c} | {fk} | {s['n_subset_q']} | {s['n_fit_q']} | {s['n_val_q']} | "
                         f"{s['mixed_fit_q_range'][0]}-{s['mixed_fit_q_range'][1]} | "
                         f"{s['mixed_val_q_range'][0]}-{s['mixed_val_q_range'][1]} | "
                         f"{s['lotus_full_nq_within']:.2f} | {s['act_within_sel_within']:.2f} | {s['delta_full_nq_within']:+.2f} |")
        lines.append(f"| **Mean** | **{fk}** | --- | --- | --- | --- | --- | **{np.mean(lw):.2f}** | **{np.mean(aw):.2f}** | **{np.mean(lw)-np.mean(aw):+.2f}** |")
    (out_dir / "e04_scarcity_audit.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_dir / 'e04_scarcity_audit.json'} and .md")


def verify_matched_provenance(info, cell, man, matched_root):
    """Validate matched.npz states.json against its own executing checkout
    (actvit-check for qt/qy/lt/ly; actvit-ext for ft/fy), since 112_actvit_protocol.py
    later added cell configs without altering matched.npz extraction."""
    require(info["seq"] == man["sha"] and info["cell"] == cell and info["revision"] == p.REVISION,
            "activation provenance mismatch (seq/cell/revision)")
    checkout = matched_root.resolve().parent.parent
    bad = []
    for fn, expected in info["code"].items():
        cand = checkout / fn
        if not cand.exists():
            cand = checkout / "docs/wave3" / fn
        if not cand.exists() or inp.sc.SHA(cand) != expected:
            bad.append(fn)
    require(not bad, f"states.json code hash mismatch vs {checkout.name}: {bad}")


def run_cell(args):
    cell = args.cell
    out_dir = Path(args.out_dir) / cell
    out_dir.mkdir(parents=True, exist_ok=True)
    done_json = out_dir / f"e14_{cell}.json"
    require(not done_json.exists() or args.overwrite, f"{done_json} exists")

    man = inp.source(cell)
    y, pid = man["label"].astype(int), man["prompt_id"].astype(int)
    matched_root = Path(args.matched_root) if args.matched_root else MATCHED_ROOTS[cell]
    folder = matched_root / cell
    info = json.loads((folder / "states.json").read_text())
    verify_matched_provenance(info, cell, man, matched_root)
    matched_path = folder / "matched.npz"
    matched_sha = inp.sc.SHA(matched_path)
    require(matched_sha == info["matched"], f"matched.npz checksum mismatch for {cell}")

    act_json = Path(args.act_scarcity_dir) / f"{cell}.json"
    lotus_json = Path(args.lotus_scarcity_dir) / f"{cell}.json"
    av = json.loads(act_json.read_text())
    lt = json.loads(lotus_json.read_text())

    raw = inp.read_features([matched_path], man)
    n_rows = len(y)
    zero_span_rows = int(np.sum(man["n_tokens"] <= 1))
    print(f"[E1-4 {cell}] loaded matched.npz {raw['core'].shape} zero_span_rows={zero_span_rows}", flush=True)

    t0 = time.monotonic()
    recs = []
    pred_arrays = {}
    for frac in FRACS:
        fk = f"{frac:.2f}"
        am = {r["seed"]: r for r in av["per_seed"][fk]}
        lm = {r["seed"]: r for r in lt["per_seed"][fk]}
        for seed in depth.SEEDS:
            ts = time.monotonic()
            tr_full, te = depth.split(man, seed)
            sub_rows, chosen_q = scarc.subset_rows(tr_full, y, pid, seed, cell, frac)
            sha16 = abl.sha_ints(chosen_q)
            ref_ids = lt["subset_prompt_ids"][str(seed)][fk]
            require(sorted(int(q) for q in chosen_q) == sorted(int(q) for q in ref_ids), "subset id mismatch")
            require(sha16 == am[seed]["subset_sha16"] == lm[seed]["subset_sha16"], "subset sha mismatch")
            fit_rows, val_rows, has_mix = scarc.split_fit_val(chosen_q, sub_rows, y, pid, seed, frac)
            require(len(np.unique(pid[fit_rows])) == am[seed]["n_fit_questions"], "n_fit mismatch")
            require(len(np.unique(pid[val_rows])) == am[seed]["n_val_questions"], "n_val mismatch")
            require(not np.intersect1d(pid[fit_rows], pid[te]).size, "fit/test leak")
            require(not np.intersect1d(pid[fit_rows], pid[val_rows]).size, "fit/val leak")

            # Strict refit of scaling, Tucker bases, and fixed 200-tree balanced RF on fit_rows only
            z = project_all_block(raw, fit_rows, seed)
            te_scores = depth.s26.fit_eval("RF", z[fit_rows], y[fit_rows], z[te], seed)
            require(te_scores.shape == te.shape and np.isfinite(te_scores).all(), "invalid test scores")
            m = metrics_both_ties(te_scores, y[te], pid[te])
            wm = am[seed]["criteria"]["within"]
            tag = f"f{int(round(frac*100)):02d}_s{seed}"
            pred_arrays[f"{tag}__score"] = te_scores.astype(np.float32)
            pred_arrays[f"{tag}__row"] = te.astype(np.int64)
            pred_arrays[f"{tag}__prompt_id"] = pid[te].astype(np.int64)
            pred_arrays[f"{tag}__beam"] = man["beam"][te].astype(np.int64)
            pred_arrays[f"{tag}__label"] = y[te].astype(np.int64)
            pred_arrays[f"{tag}__key"] = man["key"][te]
            pred_arrays[f"{tag}__fit_rows"] = fit_rows.astype(np.int64)
            pred_arrays[f"{tag}__val_rows"] = val_rows.astype(np.int64)

            rec = {
                "cell": cell, "frac": float(frac), "seed": int(seed),
                "id_provenance": "reconstructed_from_124_actvit_scarcity",
                "subset_sha16": sha16,
                "n_subset_q": int(len(chosen_q)),
                "n_fit_q": int(len(np.unique(pid[fit_rows]))),
                "n_val_q": int(len(np.unique(pid[val_rows]))),
                "n_mixed_val_q": count_mixed_q(y[val_rows], pid[val_rows]),
                "val_has_mixed": bool(has_mix),
                "lotus_fitmatch": m,
                "lotus_full_nq_within": float(lm[seed]["within_prompt_auroc"]),
                "lotus_full_nq_pooled": float(lm[seed]["pooled_auroc"]),
                "lotus_full_nq_top1_firstmin": float(lm[seed]["first_choice_mixed"]),
                "act_within_sel_within": float(wm["within_prompt_auroc_mean"]),
                "act_within_sel_pooled": float(wm["pooled_auroc_mean"]),
                "act_within_sel_top1_firstmin": float(wm["first_choice_mixed_mean"]),
                "seconds": round(time.monotonic() - ts, 1),
            }
            recs.append(rec)
            print(f"[E1-4 {cell}] f={fk} s={seed} n_fit={rec['n_fit_q']} "
                  f"fitmatch_w={100*m['within_prompt_auroc']:.2f} "
                  f"act_w={100*wm['within_prompt_auroc_mean']:.2f} "
                  f"fullnq_w={100*lm[seed]['within_prompt_auroc']:.2f} ({rec['seconds']}s)", flush=True)

    summary = {}
    for fk in ("0.05", "0.10"):
        rs = [r for r in recs if f"{r['frac']:.2f}" == fk]
        fm_w = [100.0 * r["lotus_fitmatch"]["within_prompt_auroc"] for r in rs]
        fm_p = [100.0 * r["lotus_fitmatch"]["pooled_auroc"] for r in rs]
        fm_t = [100.0 * r["lotus_fitmatch"]["first_choice_mixed"] for r in rs]
        fm_tt = [100.0 * r["lotus_fitmatch"]["first_choice_mixed_tiedmin"] for r in rs]
        av_w = [100.0 * r["act_within_sel_within"] for r in rs]
        av_p = [100.0 * r["act_within_sel_pooled"] for r in rs]
        av_t = [100.0 * r["act_within_sel_top1_firstmin"] for r in rs]
        ln_w = [100.0 * r["lotus_full_nq_within"] for r in rs]
        summary[fk] = {
            "n_subset_q": rs[0]["n_subset_q"],
            "n_fit_q": rs[0]["n_fit_q"],
            "n_val_q": rs[0]["n_val_q"],
            "lotus_fitmatch_within": float(np.mean(fm_w)),
            "lotus_fitmatch_within_std": float(np.std(fm_w, ddof=1)),
            "lotus_fitmatch_pooled": float(np.mean(fm_p)),
            "lotus_fitmatch_top1_firstmin": float(np.mean(fm_t)),
            "lotus_fitmatch_top1_tiedmin": float(np.mean(fm_tt)),
            "act_within_sel_within": float(np.mean(av_w)),
            "act_within_sel_pooled": float(np.mean(av_p)),
            "act_within_sel_top1_firstmin": float(np.mean(av_t)),
            "lotus_full_nq_within": float(np.mean(ln_w)),
            "delta_fitmatch_minus_act_within": float(np.mean(np.array(fm_w) - np.array(av_w))),
            "delta_fitmatch_minus_act_top1_firstmin": float(np.mean(np.array(fm_t) - np.array(av_t))),
            "wins_fitmatch_within": int(sum(a > b for a, b in zip(fm_w, av_w))),
            "wins_fitmatch_top1_firstmin": int(sum(a > b for a, b in zip(fm_t, av_t))),
        }

    pred_path = out_dir / f"e14_{cell}_preds.npz"
    np.savez(pred_path, **pred_arrays)
    require(inp.sc.SHA(matched_path) == matched_sha, "matched.npz mutated during run")
    atomic_json(done_json, {
        "stage": "E1-4_fitmatch_scarcity",
        "cell": cell,
        "seq_sha256": man["sha"],
        "matched_npz_sha256": matched_sha,
        "matched_npz_path": str(matched_path),
        "act_scarcity_sha256": inp.sc.SHA(act_json),
        "lotus_scarcity_sha256": inp.sc.SHA(lotus_json),
        "script_sha256": inp.sc.SHA(Path(__file__)),
        "zero_span_rows": zero_span_rows,
        "n_rows": n_rows,
        "preds_sha256": inp.sc.SHA(pred_path),
        "summary": summary,
        "per_seed": recs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    })
    print(f"[E1-4 {cell}] DONE in {round(time.monotonic() - t0, 1)}s -> {done_json}", flush=True)


def self_test():
    rng = np.random.default_rng(7)
    n_q = 40
    pid = np.repeat(np.arange(n_q), 10)
    y = rng.integers(0, 2, size=len(pid))
    tr_full = np.arange(300)
    sub_rows, chosen_q = scarc.subset_rows(tr_full, y, pid, 42, "qy", 0.37)
    fit_rows, val_rows, has_mix = scarc.split_fit_val(chosen_q, sub_rows, y, pid, 42, 0.37)
    assert not np.intersect1d(pid[fit_rows], pid[val_rows]).size
    assert np.array_equal(np.sort(np.concatenate([fit_rows, val_rows])), np.sort(sub_rows))
    assert count_mixed_q(y[val_rows], pid[val_rows]) >= (1 if has_mix else 0)
    # Tie rule test: first-min chooses idx 0 (correct=1), tied-min averages 0 and 1 (=0.5)
    mt = metrics_both_ties(np.array([0.1, 0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 1, 0, 1]), np.array([0, 0, 0, 1, 1]))
    assert abs(mt["first_choice_mixed"] - 1.0) < 1e-12
    assert abs(mt["first_choice_mixed_tiedmin"] - 0.75) < 1e-12
    assert mt["top1_ties"] == 1
    print("127_package_d_scarcity self-test PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--cell", choices=CORE_CELLS)
    ap.add_argument("--workspace", default="/home/devan/Hallucination-Detection")
    ap.add_argument("--data-dir", default="/home/devan/Hallucination-Detection/data-local")
    ap.add_argument("--matched-root", default="")
    ap.add_argument("--act-scarcity-dir", default="results/actvit_scarcity")
    ap.add_argument("--lotus-scarcity-dir", default="results/alllayer_ablations/scarcity")
    ap.add_argument("--out-dir", default="/home/devan/Hallucination-Detection/results_dec26_mandatory/package_d")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.audit_only:
        audit_only(args)
    else:
        run_cell(args)
