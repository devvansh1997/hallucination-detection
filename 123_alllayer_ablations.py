"""All-block LOTUS CPU ablations for ACL 2027 (Stokes-only, zero GPU needed).

Stages:
  params     Exact Tucker-2 vs joint vectorized parameter and MAC counts (9-block & all-block).
  scarcity   Nested question subsets (5%, 10%, 25%, 50%, 100%) on all-block LOTUS; saves subset IDs.
  streams    Summary-stream ablations (full, C, S, V, C+S, C+V, S+V, shared_SV_feat).
  residual   All-block retained cores vs Tucker-2 residual vs random residual projection (Table 22).
  leakage    Question-level vs answer-level split on all-block LOTUS (all 9 cells incl. NQ-Open).
  summarize  Combine completed stage JSONs into SUMMARY.json and SUMMARY.md.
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

inp = importlib.import_module("109_lotus_depth_inputs")
depth = importlib.import_module("110_lotus_depth_fit")
s26, s43, s44 = depth.s26, depth.s43, depth.s61.mods()["s44"]
require = inp.require

OUT = Path("results/alllayer_ablations")
CORE_CELLS = ("qt", "qy", "lt", "ly", "ft", "fy")
ALL_CELLS = CORE_CELLS + ("qn", "ln", "fn")
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
SPECS = tuple((k, int(rl), int(rd)) for k, rl, rd in depth.SPEC)
SEEDS = tuple(int(s) for s in depth.SEEDS)
MODEL_DIMS = {
    "qwen-2.5-7b-instruct": (28, 3584),
    "llama-3.1-8b": (32, 4096),
    "falcon-h1-7b-base": (44, 3072),
}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        tmp = f.name
    os.replace(tmp, path)


def sha_ints(vals):
    arr = np.asarray(sorted(int(v) for v in vals), dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def metrics(scores, y, pid):
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    require(np.isfinite(s).all() and len(s) == len(y) == len(pid), "invalid predictions")
    pooled = float(roc_auc_score(y, s))
    wp = s26.within_prompt_auroc(s, y, pid)
    within = None if wp["within_prompt_auroc"] is None else float(wp["within_prompt_auroc"])
    # First choice: lowest predicted hallucination risk per prompt; tie-broken stably by argmin.
    fc_mix_ok = fc_mix_n = fc_all_ok = fc_all_n = 0
    for q in np.unique(pid):
        idx = np.flatnonzero(pid == q)
        best = idx[np.argmin(s[idx])]
        correct = int(y[best] == 0)
        fc_all_n += 1
        fc_all_ok += correct
        if np.any(y[idx] == 0) and np.any(y[idx] == 1):
            fc_mix_n += 1
            fc_mix_ok += correct
    return {
        "pooled_auroc": pooled,
        "within_prompt_auroc": within,
        "n_pairs": int(wp["n_pairs"]),
        "first_choice_mixed": None if not fc_mix_n else float(fc_mix_ok / fc_mix_n),
        "n_mixed_questions": int(fc_mix_n),
        "first_choice_all": None if not fc_all_n else float(fc_all_ok / fc_all_n),
        "n_test_questions": int(fc_all_n),
    }


def summarize_records(records):
    keys = ("pooled_auroc", "within_prompt_auroc", "first_choice_mixed", "first_choice_all")
    out = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None]
        out[k + "_mean"] = None if not vals else float(np.mean(vals))
        out[k + "_std"] = None if not vals else float(np.std(vals))
    return out


def project_chunked(x, ul, ud, chunk=256):
    n, _, _ = x.shape
    return np.concatenate([s26.project_core(x[i:i + chunk], ul, ud) for i in range(0, n, chunk)],
                          axis=0).reshape(n, ul.shape[1] * ud.shape[1])


def reconstruct_chunked(core_flat, ul, ud, chunk=256):
    rl, rd = ul.shape[1], ud.shape[1]
    parts = []
    for i in range(0, len(core_flat), chunk):
        c = core_flat[i:i + chunk].reshape(-1, rl, rd)
        parts.append(np.einsum("pl,nld,fd->npf", ul, c, ud, optimize=True))
    return np.concatenate(parts, axis=0)


def random_orth(rows, cols, rng):
    q, _ = np.linalg.qr(rng.standard_normal((rows, cols)), mode="reduced")
    return q.astype(np.float32)


def nested_question_order(train_idx, pid, seed, tag):
    uniq = np.unique(pid[train_idx])
    h = int(hashlib.sha256(f"20261223:{tag}:{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    return rng.permutation(uniq)


def params_report(out_path=OUT / "params.json"):
    rows = []
    for model, (p_all, d) in MODEL_DIMS.items():
        for label, p_win in (("nine_block", 9), ("all_block", p_all)):
            tucker_params = joint_params = tucker_macs = joint_macs = 0
            detail = []
            for key, rl, rd in SPECS:
                p = p_win - int(key == "velocity")
                f = d * (1 if key == "core" else 2)
                tp = p * rl + f * rd
                jp = p * f * rl * rd
                # Two-mode projection cost: (P x F)(F x rd) + (rl x P)(P x rd).
                tm = p * f * rd + rl * p * rd
                jm = p * f * rl * rd
                tucker_params += tp
                joint_params += jp
                tucker_macs += tm
                joint_macs += jm
                detail.append(dict(stream=key, P=p, F=f, rl=rl, rd=rd,
                                   tucker_params=tp, joint_params=jp,
                                   tucker_macs=tm, joint_macs=jm))
            rows.append(dict(
                model=model, window=label, blocks=p_win, hidden_dim=d,
                out_dim=sum(rl * rd for _, rl, rd in SPECS),
                tucker_params=tucker_params, joint_params=joint_params,
                param_ratio_pct=round(100.0 * tucker_params / joint_params, 3),
                tucker_macs=tucker_macs, joint_macs=joint_macs,
                mac_ratio_pct=round(100.0 * tucker_macs / joint_macs, 3),
                streams=detail,
            ))
    payload = dict(stage="params", rows=rows)
    atomic_json(out_path, payload)
    for r in rows:
        print(f"{r['model']:22s} {r['window']:11s} P={r['blocks']:2d} D={r['hidden_dim']:4d} "
              f"tucker={r['tucker_params']:>10,d} ({r['tucker_params']/1e6:.2f}M) "
              f"joint={r['joint_params']:>12,d} ({r['joint_params']/1e6:.1f}M) "
              f"params={r['param_ratio_pct']:5.2f}% macs={r['mac_ratio_pct']:5.2f}%")
    return payload


def run_scarcity(cell, raw=None, man=None, out_path=None):
    require(cell in CORE_CELLS, "scarcity runs on core 6 cells")
    man = man or inp.source(cell)
    raw = raw or inp.read_features(inp.files(cell), man)
    y, pid = man["label"], man["prompt_id"]
    results = {f"{f:.2f}": [] for f in FRACTIONS}
    subsets = {}
    t0 = time.monotonic()
    for seed in SEEDS:
        tr_full, te = depth.split(man, seed)
        order = nested_question_order(tr_full, pid, seed, cell)
        subsets[str(seed)] = {}
        for frac in FRACTIONS:
            n_q = len(order) if frac >= 1.0 else max(2, int(round(frac * len(order))))
            chosen = order[:n_q]
            # Ensure both labels exist in tiny 5% draws without touching test questions.
            if len(np.unique(y[np.isin(pid, chosen)])) < 2:
                extra = n_q
                while extra < len(order) and len(np.unique(y[np.isin(pid, order[:extra])])) < 2:
                    extra += 1
                chosen = order[:extra]
            tr_sub = tr_full[np.isin(pid[tr_full], chosen)]
            require(not np.intersect1d(pid[tr_sub], pid[te]).size, "train/test question leak")
            require(len(np.unique(y[tr_sub])) == 2, "single-class training subset")
            parts = []
            for j, (key, rl, rd) in enumerate(SPECS):
                x = depth.scaled_stream(raw, key, tr_sub)
                ul, ud = s43.compute_ul_ud_randomized(x[tr_sub], rl, rd, seed + j)
                parts.append(project_chunked(x, ul, ud))
                del x, ul, ud
            z = np.concatenate(parts, axis=1)
            scores = s26.fit_eval("RF", z[tr_sub], y[tr_sub], z[te], seed)
            rec = metrics(scores, y[te], pid[te])
            rec.update(seed=seed, frac=frac, n_train_questions=int(len(chosen)),
                       n_train_answers=int(len(tr_sub)), subset_sha16=sha_ints(chosen))
            results[f"{frac:.2f}"].append(rec)
            subsets[str(seed)][f"{frac:.2f}"] = [int(q) for q in sorted(chosen)]
            print(f"[{cell}] scarcity seed={seed} frac={frac:.2f} nq={len(chosen)} "
                  f"pool={rec['pooled_auroc']:.4f} within={rec['within_prompt_auroc']:.4f} "
                  f"top1m={rec['first_choice_mixed']:.4f}", flush=True)
    summary = {k: summarize_records(v) for k, v in results.items()}
    payload = dict(stage="scarcity", cell=cell, model_dataset=list(inp.names(cell)),
                   fractions=list(FRACTIONS), seeds=list(SEEDS),
                   per_seed=results, summary=summary, subset_prompt_ids=subsets,
                   elapsed_seconds=round(time.monotonic() - t0, 1))
    atomic_json(out_path or (OUT / "scarcity" / f"{cell}.json"), payload)
    return payload


def run_streams(cell, raw=None, man=None, out_path=None):
    require(cell in CORE_CELLS, "streams runs on core 6 cells")
    man = man or inp.source(cell)
    raw = raw or inp.read_features(inp.files(cell), man)
    y, pid = man["label"], man["prompt_id"]
    conds = ("full", "C_only", "S_only", "V_only", "C_S", "C_V", "S_V", "shared_SV_feat")
    per_cond = {k: [] for k in conds}
    t0 = time.monotonic()
    for seed in SEEDS:
        tr, te = depth.split(man, seed)
        zmap = {}
        x_sv = {}
        for j, (key, rl, rd) in enumerate(SPECS):
            x = depth.scaled_stream(raw, key, tr)
            ul, ud = s43.compute_ul_ud_randomized(x[tr], rl, rd, seed + j)
            zmap[key] = project_chunked(x, ul, ud)
            if key in ("static", "velocity"):
                x_sv[key] = (x, rl, rd)
            else:
                del x
            del ul, ud
        combos = {
            "full": np.concatenate([zmap["core"], zmap["static"], zmap["velocity"]], axis=1),
            "C_only": zmap["core"],
            "S_only": zmap["static"],
            "V_only": zmap["velocity"],
            "C_S": np.concatenate([zmap["core"], zmap["static"]], axis=1),
            "C_V": np.concatenate([zmap["core"], zmap["velocity"]], axis=1),
            "S_V": np.concatenate([zmap["static"], zmap["velocity"]], axis=1),
        }
        # Shared feature basis U_D across S and V (same 2D width), separate layer bases U_L.
        xs, rls, rds = x_sv["static"]
        xv, rlv, rdv = x_sv["velocity"]
        require(rds == rdv and xs.shape[2] == xv.shape[2], "S/V feature width mismatch")
        cat = np.concatenate([xs[tr], xv[tr]], axis=1)
        _, ud_shared = s43.compute_ul_ud_randomized(cat, rls, rds, seed + 50)
        del cat
        ul_s, _ = s43.compute_ul_ud_randomized(xs[tr], rls, rds, seed + 51)
        ul_v, _ = s43.compute_ul_ud_randomized(xv[tr], rlv, rdv, seed + 52)
        zs_sh = project_chunked(xs, ul_s, ud_shared)
        zv_sh = project_chunked(xv, ul_v, ud_shared)
        combos["shared_SV_feat"] = np.concatenate([zmap["core"], zs_sh, zv_sh], axis=1)
        del xs, xv, x_sv, ul_s, ul_v, ud_shared, zs_sh, zv_sh
        for name, z in combos.items():
            scores = s26.fit_eval("RF", z[tr], y[tr], z[te], seed)
            rec = metrics(scores, y[te], pid[te])
            rec.update(seed=seed, dim=int(z.shape[1]))
            per_cond[name].append(rec)
        print(f"[{cell}] streams seed={seed} full={per_cond['full'][-1]['pooled_auroc']:.4f} "
              f"C={per_cond['C_only'][-1]['pooled_auroc']:.4f} "
              f"S={per_cond['S_only'][-1]['pooled_auroc']:.4f} "
              f"V={per_cond['V_only'][-1]['pooled_auroc']:.4f} "
              f"sharedSV={per_cond['shared_SV_feat'][-1]['pooled_auroc']:.4f}", flush=True)
    summary = {k: summarize_records(v) for k, v in per_cond.items()}
    payload = dict(stage="streams", cell=cell, model_dataset=list(inp.names(cell)),
                   conditions=list(conds), seeds=list(SEEDS),
                   per_seed=per_cond, summary=summary,
                   elapsed_seconds=round(time.monotonic() - t0, 1))
    atomic_json(out_path or (OUT / "streams" / f"{cell}.json"), payload)
    return payload


def run_residual(cell, raw=None, man=None, out_path=None):
    require(cell in CORE_CELLS, "residual runs on core 6 cells")
    man = man or inp.source(cell)
    raw = raw or inp.read_features(inp.files(cell), man)
    y, pid = man["label"], man["prompt_id"]
    arms = ("retained", "residual_tucker", "residual_rand", "retained_and_residual")
    per_arm = {k: [] for k in arms}
    var_frac = []
    t0 = time.monotonic()
    for seed in SEEDS:
        tr, te = depth.split(man, seed)
        ret_p, res_t_p, res_r_p = [], [], []
        seed_var = {}
        for j, (key, rl, rd) in enumerate(SPECS):
            x = depth.scaled_stream(raw, key, tr)
            ul, ud = s43.compute_ul_ud_randomized(x[tr], rl, rd, seed + j)
            c_ret = project_chunked(x, ul, ud)
            x_hat = reconstruct_chunked(c_ret, ul, ud)
            # Energy ratio on training rows (orthogonality check: retained + residual == total).
            tot_e = float(np.sum(x[tr].astype(np.float64) ** 2))
            res_e = float(np.sum((x[tr] - x_hat[tr]).astype(np.float64) ** 2))
            seed_var[key] = dict(retained_frac=float(1.0 - res_e / (tot_e + 1e-12)),
                                 residual_frac=float(res_e / (tot_e + 1e-12)))
            res = x - x_hat
            del x, x_hat, ul, ud
            ul_r, ud_r = s43.compute_ul_ud_randomized(res[tr], rl, rd, seed + 100 + j)
            c_res_t = project_chunked(res, ul_r, ud_r)
            rng = np.random.default_rng(seed + 200 + j)
            q_l = random_orth(res.shape[1], rl, rng)
            q_d = random_orth(res.shape[2], rd, rng)
            c_res_r = project_chunked(res, q_l, q_d)
            del res, ul_r, ud_r, q_l, q_d
            ret_p.append(c_ret)
            res_t_p.append(c_res_t)
            res_r_p.append(c_res_r)
        var_frac.append(dict(seed=seed, streams=seed_var))
        z_ret = np.concatenate(ret_p, axis=1)
        z_res_t = np.concatenate(res_t_p, axis=1)
        z_res_r = np.concatenate(res_r_p, axis=1)
        feat_map = {
            "retained": z_ret,
            "residual_tucker": z_res_t,
            "residual_rand": z_res_r,
            "retained_and_residual": np.concatenate([z_ret, z_res_t], axis=1),
        }
        for name, z in feat_map.items():
            scores = s26.fit_eval("RF", z[tr], y[tr], z[te], seed)
            rec = metrics(scores, y[te], pid[te])
            rec.update(seed=seed, dim=int(z.shape[1]))
            per_arm[name].append(rec)
        print(f"[{cell}] residual seed={seed} ret={per_arm['retained'][-1]['pooled_auroc']:.4f} "
              f"resT={per_arm['residual_tucker'][-1]['pooled_auroc']:.4f} "
              f"resR={per_arm['residual_rand'][-1]['pooled_auroc']:.4f} "
              f"both={per_arm['retained_and_residual'][-1]['pooled_auroc']:.4f}", flush=True)
    summary = {k: summarize_records(v) for k, v in per_arm.items()}
    payload = dict(stage="residual", cell=cell, model_dataset=list(inp.names(cell)),
                   arms=list(arms), seeds=list(SEEDS),
                   per_seed=per_arm, summary=summary, energy=var_frac,
                   elapsed_seconds=round(time.monotonic() - t0, 1))
    atomic_json(out_path or (OUT / "residual" / f"{cell}.json"), payload)
    return payload


def run_leakage(cell, raw=None, man=None, out_path=None):
    require(cell in ALL_CELLS, "unknown cell")
    man = man or inp.source(cell)
    raw = raw or inp.read_features(inp.files(cell), man)
    y, pid, known = man["label"], man["prompt_id"], man["known"]
    per_arm = {"question": [], "answer": []}
    deltas = []
    t0 = time.monotonic()
    for seed in SEEDS:
        tr_q, te_q = depth.split(man, seed)
        tr_a, te_a = (np.asarray(v, dtype=int)
                      for v in s44.answer_level_harp_split(known, pid, len(y), seed))
        for arm, tr, te in (("question", tr_q, te_q), ("answer", tr_a, te_a)):
            known_q = set(np.flatnonzero(known).tolist())
            overlap = len(set(pid[tr].tolist()) & set(pid[te].tolist()) & known_q)
            overlap_pct = 100.0 * overlap / max(1, len(known_q))
            parts = []
            for j, (key, rl, rd) in enumerate(SPECS):
                x = depth.scaled_stream(raw, key, tr)
                ul, ud = s43.compute_ul_ud_randomized(x[tr], rl, rd, seed + j)
                parts.append(project_chunked(x, ul, ud))
                del x, ul, ud
            z = np.concatenate(parts, axis=1)
            scores = s26.fit_eval("RF", z[tr], y[tr], z[te], seed)
            rec = metrics(scores, y[te], pid[te])
            rec.update(seed=seed, n_train=int(len(tr)), n_test=int(len(te)),
                       known_overlap_count=int(overlap),
                       known_overlap_pct=round(overlap_pct, 2))
            per_arm[arm].append(rec)
        d_pool = per_arm["answer"][-1]["pooled_auroc"] - per_arm["question"][-1]["pooled_auroc"]
        deltas.append(float(d_pool))
        print(f"[{cell}] leakage seed={seed} q={per_arm['question'][-1]['pooled_auroc']:.4f} "
              f"a={per_arm['answer'][-1]['pooled_auroc']:.4f} delta={100*d_pool:+.2f} "
              f"overlap={per_arm['answer'][-1]['known_overlap_pct']:.1f}%", flush=True)
    summary = {k: summarize_records(v) for k, v in per_arm.items()}
    summary["delta_answer_minus_question_pooled_mean"] = float(np.mean(deltas))
    summary["delta_answer_minus_question_pooled_std"] = float(np.std(deltas))
    summary["known_overlap_pct_mean"] = float(np.mean([r["known_overlap_pct"] for r in per_arm["answer"]]))
    payload = dict(stage="leakage", cell=cell, model_dataset=list(inp.names(cell)),
                   seeds=list(SEEDS), per_seed=per_arm, summary=summary,
                   elapsed_seconds=round(time.monotonic() - t0, 1))
    atomic_json(out_path or (OUT / "leakage" / f"{cell}.json"), payload)
    return payload


def summarize_all(out_dir=OUT):
    out_dir = Path(out_dir)
    md = ["# All-Block LOTUS CPU Ablations Summary", ""]
    agg = {}
    pfile = out_dir / "params.json"
    if pfile.exists():
        pdata = json.loads(pfile.read_text())
        agg["params"] = pdata
        md += ["## Parameter & MAC Counts", "",
               "| Model | Window | Blocks | Width | Tucker Params | Joint Params | Param % | MAC % |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in pdata["rows"]:
            md.append(f"| {r['model']} | {r['window']} | {r['blocks']} | {r['hidden_dim']} | "
                      f"{r['tucker_params']:,} | {r['joint_params']:,} | {r['param_ratio_pct']:.2f}% | "
                      f"{r['mac_ratio_pct']:.2f}% |")
        md.append("")
    for stage, cells, key_fn in (
        ("scarcity", CORE_CELLS, lambda d: [f"{f:.2f}" for f in FRACTIONS]),
        ("streams", CORE_CELLS, lambda d: d["conditions"]),
        ("residual", CORE_CELLS, lambda d: d["arms"]),
    ):
        found = {}
        for cell in cells:
            fp = out_dir / stage / f"{cell}.json"
            if fp.exists():
                found[cell] = json.loads(fp.read_text())
        if found:
            agg[stage] = {c: d["summary"] for c, d in found.items()}
            cols = key_fn(next(iter(found.values())))
            md += [f"## {stage.title()} (within-prompt / pooled AUROC %)", "",
                   "| Cell | " + " | ".join(cols) + " |",
                   "|---|" + "|".join(["---:"] * len(cols)) + "|"]
            for cell, d in found.items():
                vals = []
                for k in cols:
                    s = d["summary"][k]
                    w = s["within_prompt_auroc_mean"]
                    p = s["pooled_auroc_mean"]
                    vals.append(f"{100*w:.2f} / {100*p:.2f}")
                md.append(f"| {cell} | " + " | ".join(vals) + " |")
            md.append("")
    lfound = {}
    for cell in ALL_CELLS:
        fp = out_dir / "leakage" / f"{cell}.json"
        if fp.exists():
            lfound[cell] = json.loads(fp.read_text())
    if lfound:
        agg["leakage"] = {c: d["summary"] for c, d in lfound.items()}
        md += ["## Split Leakage (All-Block LOTUS)", "",
               "| Cell | Question Pool | Answer Pool | Delta (pts) | Known Overlap % | Question Within |",
               "|---|---:|---:|---:|---:|---:|"]
        for cell, d in lfound.items():
            s = d["summary"]
            md.append(f"| {cell} | {100*s['question']['pooled_auroc_mean']:.2f} | "
                      f"{100*s['answer']['pooled_auroc_mean']:.2f} | "
                      f"{100*s['delta_answer_minus_question_pooled_mean']:+.2f} | "
                      f"{s['known_overlap_pct_mean']:.1f}% | "
                      f"{100*s['question']['within_prompt_auroc_mean']:.2f} |")
        md.append("")
    atomic_json(out_dir / "SUMMARY.json", agg)
    (out_dir / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def self_test():
    print("=" * 72)
    print("  SELF-TEST: 123_alllayer_ablations")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pr = params_report(tmp / "params.json")
        q9 = next(r for r in pr["rows"] if r["model"] == "qwen-2.5-7b-instruct" and r["window"] == "nine_block")
        l9 = next(r for r in pr["rows"] if r["model"] == "llama-3.1-8b" and r["window"] == "nine_block")
        assert round(q9["tucker_params"] / 1e6, 2) == 1.15 and round(q9["joint_params"] / 1e6, 1) == 45.6
        assert round(l9["tucker_params"] / 1e6, 2) == 1.31 and round(l9["joint_params"] / 1e6, 1) == 52.2
        print("  [PASS] params match main.tex 1.15M/45.6M and 1.31M/52.2M exactly")

        rng = np.random.default_rng(7)
        nq, kb, L1, D = 80, 10, 11, 72
        n = nq * kb
        pid = np.repeat(np.arange(nq), kb)
        sig = rng.normal(size=(nq, D))
        # Inject both prompt-independent answer signal and prompt-specific signal.
        y = np.tile(np.array([0, 1] * 5), nq)
        base = np.zeros((n, L1, D), dtype=np.float32)
        for i in range(n):
            base[i] = 0.5 * sig[pid[i]] + (1.2 if y[i] else -1.2) * np.linspace(0.5, 1.5, D)
        base += 0.4 * rng.standard_normal(base.shape).astype(np.float32)
        known, _ = s44.derive_is_known(y, pid)
        man = {"label": y, "prompt_id": pid, "known": known}
        raw = {"core": base, "q95": base + 0.1, "q05": base - 0.1,
               "v95": base[:, 1:] - base[:, :-1] + 0.05, "v05": base[:, 1:] - base[:, :-1] - 0.05}
        global SEEDS
        saved = SEEDS
        SEEDS = (42,)
        try:
            sc = run_scarcity("qy", raw=raw, man=man, out_path=tmp / "scarcity" / "qy.json")
            assert sc["summary"]["1.00"]["pooled_auroc_mean"] > 0.85
            assert set(sc["subset_prompt_ids"]["42"]["0.05"]) <= set(sc["subset_prompt_ids"]["42"]["0.10"])
            st = run_streams("qy", raw=raw, man=man, out_path=tmp / "streams" / "qy.json")
            assert st["summary"]["full"]["pooled_auroc_mean"] > 0.85
            rs = run_residual("qy", raw=raw, man=man, out_path=tmp / "residual" / "qy.json")
            e = rs["energy"][0]["streams"]["core"]
            assert abs(e["retained_frac"] + e["residual_frac"] - 1.0) < 1e-4
            lk = run_leakage("qy", raw=raw, man=man, out_path=tmp / "leakage" / "qy.json")
            assert lk["summary"]["known_overlap_pct_mean"] > 80.0
            summarize_all(tmp)
            assert (tmp / "SUMMARY.md").exists() and (tmp / "SUMMARY.json").exists()
        finally:
            SEEDS = saved
    print("  [PASS] all 5 stages + summarize passed on synthetic data")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["params", "scarcity", "streams", "residual", "leakage",
                                      "summarize", "self-test"])
    ap.add_argument("--cell", choices=ALL_CELLS)
    args = ap.parse_args()
    if args.stage == "self-test":
        self_test()
    elif args.stage == "params":
        params_report()
    elif args.stage == "summarize":
        summarize_all()
    else:
        require(args.cell, "--cell required for " + args.stage)
        fn = {"scarcity": run_scarcity, "streams": run_streams,
              "residual": run_residual, "leakage": run_leakage}[args.stage]
        fn(args.cell)


if __name__ == "__main__":
    main()
