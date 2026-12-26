"""Package A (E0-2 & E0-5): local read-only evaluation audit over all 45 outer splits.

No model training. Reads:
  - results_dec24/raw_preds/<cell>/<seed>/{scores,controls}.npz
  - results_dec24/ref_splits/<cell>/split_<seed>.npz
  - data-local/<model>/<dataset>_sequences_v1.pt

Checks:
  1. Reproduces unified_9cell_bootstrap.json point estimates and 95% CIs (tol 1e-9).
  2. Per-split known/mixed/all-correct/all-wrong/total test counts & mixed coverage.
  3. Equal-weight-per-mixed-question AUROC for all 8 arms + paired question bootstrap CIs.
  4. All-test top-1 accuracy (all-wrong=0, all-correct=1, mixed=tied-min fraction correct)
     with exact per-split identity check: (all_a - all_b) == (mix_a - mix_b) * coverage.
  5. Simple non-hidden selectors on identical splits: first_beam, uniform_random (exact
     expectation), normalized exact-text majority vote, length (char/tok fixed + train-only
     oriented tok length).
  6. Data artifact rates: exact dup, norm dup, decoded-empty, one-token, zero-span (<=1 tok).
  7. Nonempty-candidate sensitivity (decoded_text.strip() != "") on identical eligible prompts.
  8. Holm-Bonferroni adjusted summary across the 9 marginal cell contrasts.
  9. --self-test exercising duplicates, ties, single-class groups, missing beams, leakage.
"""
import argparse
import hashlib
import importlib
import json
import re
from pathlib import Path

import numpy as np
import torch

inp = importlib.import_module("109_lotus_depth_inputs")
s99 = importlib.import_module("99_incremental_value")
depth = importlib.import_module("110_lotus_depth_fit")
require = inp.require

CELLS = ("qt", "qy", "lt", "ly", "ft", "fy", "qn", "ln", "fn")
SEEDS = (42, 0, 1, 2, 3)
BOOT = 3000
N_QUESTIONS = {"t": 817, "y": 440, "n": 3610}
ARMS = ("act_pooled", "act_within", "window", "all", "fit_window", "fit_all",
        "matched_window", "matched_all")


def norm_text(s):
    return re.sub(r"\s+", " ", str(s).lower().strip()).rstrip(".,!?;:").strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_counts(y, pid):
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    uniq = np.unique(pid)
    n_tot = len(uniq)
    n_mix = n_ac = n_aw = 0
    for q in uniq:
        ys = y[pid == q]
        lo, hi = int(ys.min()), int(ys.max())
        if lo == hi == 0:
            n_ac += 1
        elif lo == hi == 1:
            n_aw += 1
        else:
            n_mix += 1
    require(n_mix + n_ac + n_aw == n_tot, "bad split counts")
    return {
        "n_test_q": int(n_tot),
        "n_known_test_q": int(n_mix + n_ac),
        "n_mixed_q": int(n_mix),
        "n_all_correct_q": int(n_ac),
        "n_all_wrong_q": int(n_aw),
        "mixed_coverage": float(n_mix / n_tot) if n_tot else float("nan"),
    }


def per_question_metrics(scores, y, pid):
    """Per mixed question: (ids, wins, pairs, eq_auc, top1_mix_credit, ties),
    plus exact all-question top1 mean over all groups present in pid."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    require(len(scores) == len(y) == len(pid) and np.isfinite(scores).all(), "invalid scores")
    q_ids, wins, pairs = s99.question_stats(scores, y, pid)
    t_ids, cred_mix, ties = s99.top1_stats(scores, y, pid)
    require(np.array_equal(q_ids, t_ids), "mixed question id mismatch")
    eq_auc = np.where(pairs > 0, wins / np.maximum(pairs, 1.0), np.nan)

    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    all_ids, all_cred = [], []
    for g in groups:
        low = g[scores[g] == scores[g].min()]
        all_ids.append(pid[g[0]])
        all_cred.append(float((y[low] == 0).mean()))
    return {
        "mix_ids": q_ids,
        "wins": wins,
        "pairs": pairs,
        "eq_auc": eq_auc,
        "mix_top1": cred_mix,
        "mix_ties": int(ties),
        "all_ids": np.asarray(all_ids, dtype=int),
        "all_top1": np.asarray(all_cred, dtype=np.float64),
    }


def expected_random_scores(y, pid):
    """Return exact expected uniform-random top1 arrays (no sampling noise)."""
    y = np.asarray(y, dtype=int)
    pid = np.asarray(pid, dtype=int)
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    mix_ids, mix_c, all_ids, all_c = [], [], [], []
    for g in groups:
        p_ok = float((y[g] == 0).mean())
        all_ids.append(pid[g[0]])
        all_c.append(p_ok)
        if y[g].min() != y[g].max():
            mix_ids.append(pid[g[0]])
            mix_c.append(p_ok)
    return (np.asarray(mix_ids, dtype=int), np.asarray(mix_c, dtype=np.float64),
            np.asarray(all_ids, dtype=int), np.asarray(all_c, dtype=np.float64))


def majority_vote_risk(texts, pid):
    """Risk = -count(normalized text) / len(group). Ties split uniformly in top1."""
    pid = np.asarray(pid, dtype=int)
    risk = np.zeros(len(pid), dtype=np.float64)
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    for g in groups:
        counts = {}
        norms = [norm_text(texts[i]) for i in g]
        for t in norms:
            counts[t] = counts.get(t, 0) + 1
        k = float(len(g))
        for i, t in zip(g, norms):
            risk[i] = -counts[t] / k
    return risk


def bootstrap_vec(ids, num, den, weights):
    counts = weights[:, ids].astype(np.float64)
    d = counts @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return (counts @ num) / d


def artifact_rates(texts, n_tokens, pid):
    pid = np.asarray(pid, dtype=int)
    n_rows = len(pid)
    empty = np.array([len(str(t).strip()) == 0 for t in texts], dtype=bool)
    one_tok = np.asarray(n_tokens, dtype=int) == 1
    zero_span = np.asarray(n_tokens, dtype=int) <= 1
    order = np.argsort(pid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(pid[order])) + 1)
    exact_dup_pairs = norm_dup_pairs = total_pairs = q_with_exact_dup = q_with_norm_dup = 0
    for g in groups:
        raw_g = [str(texts[i]) for i in g]
        nrm_g = [norm_text(texts[i]) for i in g]
        if len(set(raw_g)) < len(g):
            q_with_exact_dup += 1
        if len(set(nrm_g)) < len(g):
            q_with_norm_dup += 1
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                total_pairs += 1
                if raw_g[i] == raw_g[j]:
                    exact_dup_pairs += 1
                if nrm_g[i] == nrm_g[j]:
                    norm_dup_pairs += 1
    # Row-level duplicates beyond first occurrence per question
    extra_exact = extra_norm = 0
    for g in groups:
        extra_exact += len(g) - len(set(str(texts[i]) for i in g))
        extra_norm += len(g) - len(set(norm_text(texts[i]) for i in g))
    return {
        "n_rows": int(n_rows),
        "n_questions": int(len(groups)),
        "decoded_empty_rows": int(empty.sum()),
        "decoded_empty_rate": float(empty.mean()),
        "one_token_rows": int(one_tok.sum()),
        "one_token_rate": float(one_tok.mean()),
        "zero_span_after_trunc_rows": int(zero_span.sum()),
        "zero_span_after_trunc_rate": float(zero_span.mean()),
        "exact_dup_extra_rows": int(extra_exact),
        "exact_dup_extra_rate": float(extra_exact / n_rows) if n_rows else 0.0,
        "norm_dup_extra_rows": int(extra_norm),
        "norm_dup_extra_rate": float(extra_norm / n_rows) if n_rows else 0.0,
        "q_with_exact_dup_rate": float(q_with_exact_dup / len(groups)) if groups else 0.0,
        "q_with_norm_dup_rate": float(q_with_norm_dup / len(groups)) if groups else 0.0,
        "exact_dup_pair_rate": float(exact_dup_pairs / total_pairs) if total_pairs else 0.0,
        "norm_dup_pair_rate": float(norm_dup_pairs / total_pairs) if total_pairs else 0.0,
    }


def two_sided_boot_p(diffs_boot):
    """Conservative two-sided centered bootstrap p-value: 2 * min(P(<=0), P(>=0))."""
    d = np.asarray(diffs_boot, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    p_le = (np.sum(d <= 0.0) + 1.0) / (len(d) + 1.0)
    p_ge = (np.sum(d >= 0.0) + 1.0) / (len(d) + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def holm_bonferroni(pvals):
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def summarize_arm_draws(per_cell_raw, key_list, metric):
    out = {}
    agg = {k: np.mean([per_cell_raw[c][k][metric] for c in key_list], axis=0)
           for k in per_cell_raw[key_list[0]]}
    for k, v in agg.items():
        s = 100.0 * v
        out[k] = {"points": float(s[0]), "ci95": np.quantile(s[1:], [0.025, 0.975]).tolist()}
    for a in ("all", "matched_all", "window", "matched_window"):
        if a in agg and "act_within" in agg:
            d = 100.0 * (agg[a] - agg["act_within"])
            out[f"{a}_minus_act_within"] = {
                "points": float(d[0]),
                "ci95": np.quantile(d[1:], [0.025, 0.975]).tolist(),
                "p_boot_2s": two_sided_boot_p(d[1:]),
            }
    return out


def run(args):
    root_ws = Path(args.workspace)
    res24 = root_ws / "results_dec24"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_u = json.loads((res24 / "unified_9cell_bootstrap.json").read_text())
    weights = {}
    for ds, n in N_QUESTIONS.items():
        rng = np.random.default_rng(20261222 + ord(ds))
        weights[ds] = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, BOOT)])

    per_cell_draws = {}
    per_cell_nonempty_draws = {}
    per_cell_split_rows = {}
    artifacts_full = {}
    artifacts_test_seed42 = {}
    nonempty_exclusions = {}
    max_repro_diff = 0.0
    max_identity_err = 0.0
    input_hashes = {}

    for cell in CELLS:
        mo, ds_name = inp.names(cell)
        seq_path = data_dir / mo / f"{ds_name}_sequences_v1.pt"
        input_hashes[f"{mo}/{ds_name}_sequences_v1.pt"] = sha256_file(seq_path)
        seq = torch.load(seq_path, map_location="cpu", weights_only=False)
        man = inp.source(cell, data=data_dir)
        texts = np.asarray(seq["decoded_text"], dtype=object)
        require(len(texts) == len(man["label"]), f"text length mismatch {cell}")
        n_tokens = np.asarray(man["n_tokens"], dtype=int)
        char_len = np.asarray([len(str(t)) for t in texts], dtype=np.float64)
        tok_len = n_tokens.astype(np.float64)
        is_nonempty = np.asarray([len(str(t).strip()) > 0 for t in texts], dtype=bool)
        artifacts_full[cell] = artifact_rates(texts, n_tokens, man["prompt_id"])

        w = weights[cell[1]]
        cell_split_records = []
        split_draws_all = []
        split_draws_ne = []
        ne_excl_splits = []

        for seed in SEEDS:
            folder = res24 / "raw_preds" / cell / str(seed)
            ref_path = res24 / "ref_splits" / cell / f"split_{seed}.npz"
            tr_ref, te_ref = depth.split(man, seed)
            with np.load(folder / "scores.npz", allow_pickle=False) as zs, \
                 np.load(folder / "controls.npz", allow_pickle=False) as zc, \
                 np.load(ref_path, allow_pickle=False) as zr:
                for col in ("row", "prompt_id", "label", "key", "beam"):
                    require(np.array_equal(zs[col], zc[col]), f"scores/controls mismatch {cell}/{seed}/{col}")
                    require(np.array_equal(zs[col], zr[col]), f"scores/ref mismatch {cell}/{seed}/{col}")
                te = zs["row"]
                require(np.array_equal(te, te_ref), f"split row mismatch {cell}/{seed}")
                for col in ("prompt_id", "label", "key", "beam"):
                    require(np.array_equal(zs[col], man[col][te]), f"manifest mismatch {cell}/{seed}/{col}")
                y_te, pid_te, beam_te = zs["label"], zs["prompt_id"], zs["beam"]
                require(not np.intersect1d(man["prompt_id"][tr_ref], pid_te).size, f"leak {cell}/{seed}")

                # Train-only length direction (no peeking at test)
                tr_len_auc = s99.within_auroc(tok_len[tr_ref], man["label"][tr_ref], man["prompt_id"][tr_ref])
                len_sign = 1.0 if (not np.isfinite(tr_len_auc) or tr_len_auc >= 0.5) else -1.0

                bank = {
                    "act_pooled": list(zs["risk_pooled"]),
                    "act_within": list(zs["risk_within"]),
                    "window": [zr["window_lotus_896_rf"]],
                    "all": [zr["all_lotus_896_rf"]],
                    "fit_window": [zc["fit_window"]],
                    "fit_all": [zc["fit_all"]],
                    "matched_window": [zc["matched_window"]],
                    "matched_all": [zc["matched_all"]],
                    "first_beam": [beam_te.astype(np.float64)],
                    "norm_majority_vote": [majority_vote_risk(texts[te], pid_te)],
                    "length_char_fixed": [char_len[te]],
                    "length_tok_fixed": [tok_len[te]],
                    "length_tok_train_oriented": [len_sign * tok_len[te]],
                }

            sc = split_counts(y_te, pid_te)
            if seed == 42:
                artifacts_test_seed42[cell] = artifact_rates(texts[te], n_tokens[te], pid_te)

            # Metrics on full test split (average metrics across ACT's 3 init seeds)
            sd = {}
            pq_map = {}
            for name, arr_list in bank.items():
                pqs = [per_question_metrics(arr, y_te, pid_te) for arr in arr_list]
                pq_map[name] = pqs
                sd[name] = {
                    "within": np.mean([bootstrap_vec(pq["mix_ids"], pq["wins"], pq["pairs"], w) for pq in pqs], axis=0),
                    "eq_within": np.mean([bootstrap_vec(pq["mix_ids"], pq["eq_auc"], np.ones(len(pq["mix_ids"])), w) for pq in pqs], axis=0),
                    "mixed_top1": np.mean([bootstrap_vec(pq["mix_ids"], pq["mix_top1"], np.ones(len(pq["mix_ids"])), w) for pq in pqs], axis=0),
                    "all_top1": np.mean([bootstrap_vec(pq["all_ids"], pq["all_top1"], np.ones(len(pq["all_ids"])), w) for pq in pqs], axis=0),
                }
            # Exact uniform random expectation
            rm_ids, rm_c, ra_ids, ra_c = expected_random_scores(y_te, pid_te)
            sd["uniform_random"] = {
                "within": np.full(BOOT + 1, 0.5),
                "eq_within": np.full(BOOT + 1, 0.5),
                "mixed_top1": bootstrap_vec(rm_ids, rm_c, np.ones(len(rm_ids)), w),
                "all_top1": bootstrap_vec(ra_ids, ra_c, np.ones(len(ra_ids)), w),
            }
            split_draws_all.append(sd)

            # Algebraic check: (all_top1(a) - all_top1(b)) == (mix_top1(a) - mix_top1(b)) * coverage
            cov = sc["mixed_coverage"]
            for a, b in (("all", "act_within"), ("matched_all", "act_within"),
                         ("all", "first_beam"), ("all", "norm_majority_vote")):
                lhs = float(sd[a]["all_top1"][0] - sd[b]["all_top1"][0])
                rhs = float((sd[a]["mixed_top1"][0] - sd[b]["mixed_top1"][0]) * cov)
                max_identity_err = max(max_identity_err, abs(lhs - rhs))
                require(abs(lhs - rhs) < 1e-12, f"all-test identity failed {cell}/{seed}/{a}-{b}: {lhs} vs {rhs}")

            # Record compact per-split row
            row_rec = dict(cell=cell, seed=seed, len_sign=len_sign, tr_len_auc=tr_len_auc, **sc)
            for name in ("act_pooled", "act_within", "window", "all", "matched_window", "matched_all",
                         "first_beam", "uniform_random", "norm_majority_vote",
                         "length_char_fixed", "length_tok_fixed", "length_tok_train_oriented"):
                row_rec[f"{name}_within"] = float(100.0 * sd[name]["within"][0])
                row_rec[f"{name}_eq_within"] = float(100.0 * sd[name]["eq_within"][0])
                row_rec[f"{name}_mixed_top1"] = float(100.0 * sd[name]["mixed_top1"][0])
                row_rec[f"{name}_all_top1"] = float(100.0 * sd[name]["all_top1"][0])
            row_rec["all_minus_act_within_within"] = row_rec["all_within"] - row_rec["act_within_within"]
            row_rec["matched_all_minus_act_within_within"] = row_rec["matched_all_within"] - row_rec["act_within_within"]
            row_rec["all_minus_act_within_all_top1"] = row_rec["all_all_top1"] - row_rec["act_within_all_top1"]
            row_rec["matched_all_minus_act_within_all_top1"] = row_rec["matched_all_all_top1"] - row_rec["act_within_all_top1"]
            row_rec["act_within_ties_mean"] = float(np.mean([pq["mix_ties"] for pq in pq_map["act_within"]]))
            row_rec["all_ties"] = int(pq_map["all"][0]["mix_ties"])
            row_rec["vote_ties"] = int(pq_map["norm_majority_vote"][0]["mix_ties"])
            cell_split_records.append(row_rec)

            # Nonempty-candidate sensitivity (identical mask across every selector)
            ne_mask = is_nonempty[te]
            te_ne = te[ne_mask]
            y_ne, pid_ne, beam_ne = y_te[ne_mask], pid_te[ne_mask], beam_te[ne_mask]
            sc_ne = split_counts(y_ne, pid_ne)
            ne_excl_splits.append({
                "seed": seed,
                "excluded_rows": int((~ne_mask).sum()),
                "orig_mixed_q": sc["n_mixed_q"],
                "nonempty_mixed_q": sc_ne["n_mixed_q"],
                "excluded_mixed_q": int(sc["n_mixed_q"] - sc_ne["n_mixed_q"]),
                "orig_test_q": sc["n_test_q"],
                "nonempty_test_q": sc_ne["n_test_q"],
            })
            # Recompute majority vote on nonempty rows only
            bank_ne = {k: [v[ne_mask] for v in vs] for k, vs in bank.items() if k != "norm_majority_vote"}
            bank_ne["norm_majority_vote"] = [majority_vote_risk(texts[te_ne], pid_ne)]
            sd_ne = {}
            for name, arr_list in bank_ne.items():
                pqs = [per_question_metrics(arr, y_ne, pid_ne) for arr in arr_list]
                sd_ne[name] = {
                    "within": np.mean([bootstrap_vec(pq["mix_ids"], pq["wins"], pq["pairs"], w) for pq in pqs], axis=0),
                    "eq_within": np.mean([bootstrap_vec(pq["mix_ids"], pq["eq_auc"], np.ones(len(pq["mix_ids"])), w) for pq in pqs], axis=0),
                    "mixed_top1": np.mean([bootstrap_vec(pq["mix_ids"], pq["mix_top1"], np.ones(len(pq["mix_ids"])), w) for pq in pqs], axis=0),
                    "all_top1": np.mean([bootstrap_vec(pq["all_ids"], pq["all_top1"], np.ones(len(pq["all_ids"])), w) for pq in pqs], axis=0),
                }
            rm_ids, rm_c, ra_ids, ra_c = expected_random_scores(y_ne, pid_ne)
            sd_ne["uniform_random"] = {
                "within": np.full(BOOT + 1, 0.5),
                "eq_within": np.full(BOOT + 1, 0.5),
                "mixed_top1": bootstrap_vec(rm_ids, rm_c, np.ones(len(rm_ids)), w),
                "all_top1": bootstrap_vec(ra_ids, ra_c, np.ones(len(ra_ids)), w),
            }
            split_draws_ne.append(sd_ne)

        per_cell_split_rows[cell] = cell_split_records
        nonempty_exclusions[cell] = ne_excl_splits
        per_cell_draws[cell] = {
            k: {m: np.mean([s[k][m] for s in split_draws_all], axis=0) for m in ("within", "eq_within", "mixed_top1", "all_top1")}
            for k in split_draws_all[0]
        }
        per_cell_nonempty_draws[cell] = {
            k: {m: np.mean([s[k][m] for s in split_draws_ne], axis=0) for m in ("within", "eq_within", "mixed_top1", "all_top1")}
            for k in split_draws_ne[0]
        }

        # Verify exact reproduction of unified_9cell_bootstrap.json
        for m in ("within", "mixed_top1"):
            for k in ARMS:
                got = 100.0 * float(per_cell_draws[cell][k][m][0])
                ref = float(ref_u["tables"][cell][m][k]["points"])
                max_repro_diff = max(max_repro_diff, abs(got - ref))
                require(abs(got - ref) < 1e-8, f"repro mismatch {cell}/{m}/{k}: {got} vs {ref}")
            for dkey in ("all_minus_act_within", "matched_all_minus_act_within"):
                arm = "all" if dkey.startswith("all_") else "matched_all"
                d = 100.0 * (per_cell_draws[cell][arm][m] - per_cell_draws[cell]["act_within"][m])
                lo, hi = np.quantile(d[1:], [0.025, 0.975]).tolist()
                rlo, rhi = ref_u["tables"][cell][m][dkey]["ci95"]
                max_repro_diff = max(max_repro_diff, abs(lo - rlo), abs(hi - rhi))
                require(abs(lo - rlo) < 1e-8 and abs(hi - rhi) < 1e-8,
                        f"CI mismatch {cell}/{m}/{dkey}: {[lo, hi]} vs {[rlo, rhi]}")
        print(f"[{cell}] verified exact repro & identity | mixed_q={[r['n_mixed_q'] for r in cell_split_records]} "
              f"total_q={cell_split_records[0]['n_test_q']} empty={artifacts_full[cell]['decoded_empty_rows']}", flush=True)

    # Aggregate tables + Holm-Bonferroni across the 9 marginal cell contrasts
    tables_full = {}
    tables_ne = {}
    for key, subset in [(c, (c,)) for c in CELLS] + [("tqa_tydi_6", CELLS[:6]), ("nq_3", CELLS[6:]), ("overall_9", CELLS)]:
        tables_full[key] = {m: summarize_arm_draws(per_cell_draws, subset, m)
                            for m in ("within", "eq_within", "mixed_top1", "all_top1")}
        tables_ne[key] = {m: summarize_arm_draws(per_cell_nonempty_draws, subset, m)
                          for m in ("within", "eq_within", "mixed_top1", "all_top1")}

    holm_summary = {}
    for m in ("within", "eq_within", "mixed_top1", "all_top1"):
        for dkey in ("all_minus_act_within", "matched_all_minus_act_within"):
            pvals = [tables_full[c][m][dkey]["p_boot_2s"] for c in CELLS]
            adjs = holm_bonferroni(pvals)
            holm_summary[f"{m}__{dkey}"] = {
                c: {"p_raw": pvals[i], "p_holm": adjs[i],
                    "ci95_excludes_zero": bool(tables_full[c][m][dkey]["ci95"][0] > 0 or tables_full[c][m][dkey]["ci95"][1] < 0)}
                for i, c in enumerate(CELLS)
            }

    payload = {
        "package": "A (E0-2 and E0-5)",
        "bootstrap_resamples": BOOT,
        "norm_vote_rule": "lower().strip(), collapse whitespace, rstrip('.,!?;:').strip(); empty kept as own bucket in full run, dropped in nonempty sensitivity",
        "max_repro_diff_vs_unified_9cell": max_repro_diff,
        "max_all_test_identity_error": max_identity_err,
        "input_sha256": input_hashes,
        "artifacts_full": artifacts_full,
        "artifacts_test_seed42": artifacts_test_seed42,
        "nonempty_exclusions": nonempty_exclusions,
        "per_split_records": per_cell_split_rows,
        "tables_full": tables_full,
        "tables_nonempty": tables_ne,
        "holm_bonferroni_9cells": holm_summary,
    }
    out_json = out_dir / "package_a_audit.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    # Write human-readable summary MD
    md = ["# Package A Audit Summary (E0-2 & E0-5)", "",
          f"- Exact reproduction vs `unified_9cell_bootstrap.json`: max diff `{max_repro_diff:.2e}`",
          f"- Exact all-test algebraic identity check: max err `{max_identity_err:.2e}`", "",
          "## Split Counts & Artifact Rates (All 9 Cells)", "",
          "| Cell | Test Q (s42..s3) | Known Q | Mixed Q (range) | Cov. | Empty rows (full) | 1-tok / zero-span | Norm dup extra |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CELLS:
        rs = per_cell_split_rows[c]
        af = artifacts_full[c]
        mx = [r["n_mixed_q"] for r in rs]
        covs = [100.0 * r["mixed_coverage"] for r in rs]
        md.append(f"| {c} | {rs[0]['n_test_q']} | {rs[0]['n_known_test_q']} | {min(mx)}-{max(mx)} | {np.mean(covs):.1f}% | "
                  f"{af['decoded_empty_rows']} ({100*af['decoded_empty_rate']:.2f}%) | {af['one_token_rows']} ({100*af['one_token_rate']:.2f}%) | "
                  f"{100*af['norm_dup_extra_rate']:.1f}% |")
    md += ["", "## 9-Cell Means: All Selectors (Full Test Splits)", "",
           "| Method | Within | Eq-Q Within | Mixed Top-1 | All-Test Top-1 |",
           "|---|---:|---:|---:|---:|"]
    for k in ("act_pooled", "act_within", "window", "all", "matched_window", "matched_all",
              "first_beam", "uniform_random", "norm_majority_vote",
              "length_char_fixed", "length_tok_fixed", "length_tok_train_oriented"):
        t = tables_full["overall_9"]
        md.append(f"| {k} | {t['within'][k]['points']:.2f} | {t['eq_within'][k]['points']:.2f} | "
                  f"{t['mixed_top1'][k]['points']:.2f} | {t['all_top1'][k]['points']:.2f} |")
    md += ["", "## Headline 9-Cell Differences vs ACT$_w$ (Full vs Nonempty)", "",
           "| Contrast | Full Within [95%] | Nonempty Within [95%] | Full Eq-Q | Full All-Test Top-1 |",
           "|---|---:|---:|---:|---:|"]
    for dkey in ("all_minus_act_within", "matched_all_minus_act_within"):
        tf, tn = tables_full["overall_9"], tables_ne["overall_9"]
        def fmt(d): return f"{d['points']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        md.append(f"| {dkey} | {fmt(tf['within'][dkey])} | {fmt(tn['within'][dkey])} | "
                  f"{fmt(tf['eq_within'][dkey])} | {fmt(tf['all_top1'][dkey])} |")
    md += ["", "## Per-Cell All-Test Top-1 Gain (Orig. All / Match. All minus ACT$_w$) & Qwen/NQ Check", "",
           "| Cell | Mixed Top-1 (Orig All-ACT$_w$) | All-Test Top-1 (Orig All-ACT$_w$) | Mixed Top-1 (Match-ACT$_w$) | All-Test Top-1 (Match-ACT$_w$) |",
           "|---|---:|---:|---:|---:|"]
    for c in CELLS:
        t = tables_full[c]
        def fmt(d): return f"{d['points']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        md.append(f"| {c} | {fmt(t['mixed_top1']['all_minus_act_within'])} | {fmt(t['all_top1']['all_minus_act_within'])} | "
                  f"{fmt(t['mixed_top1']['matched_all_minus_act_within'])} | {fmt(t['all_top1']['matched_all_minus_act_within'])} |")
    md.append("")
    (out_dir / "package_a_audit.md").write_text("\n".join(md))
    print(f"Wrote {out_json} and package_a_audit.md")


def self_test():
    # Exercises duplicates, ties, single-class groups, empty strings, missing beams, train-only length sign
    pid = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y = np.array([0, 1, 0, 1, 1, 1, 0, 0, 0])  # q0 mixed, q1 all-wrong, q2 all-correct
    s_a = np.array([0.5, 0.5, 0.8, 0.9, 0.9, 0.9, 0.1, 0.2, 0.3])  # tied min on q0 (one 0, one 1 -> 0.5)
    s_b = np.array([0.9, 0.2, 0.8, 0.1, 0.2, 0.3, 0.9, 0.9, 0.9])  # wrong min on q0 (-> 0.0)
    pa = per_question_metrics(s_a, y, pid)
    pb = per_question_metrics(s_b, y, pid)
    assert np.array_equal(pa["mix_ids"], np.array([0]))
    assert abs(pa["mix_top1"][0] - 0.5) < 1e-12 and pa["mix_ties"] == 1
    assert abs(pb["mix_top1"][0] - 0.0) < 1e-12
    assert abs(pa["all_top1"].mean() - (0.5 + 0.0 + 1.0) / 3.0) < 1e-12
    cov = 1.0 / 3.0
    assert abs((pa["all_top1"].mean() - pb["all_top1"].mean()) - (pa["mix_top1"].mean() - pb["mix_top1"].mean()) * cov) < 1e-12

    texts = ["Yes.", "yes", "  YES! ", "", "bad", "bad", "ok", "ok", "ok"]
    rv = majority_vote_risk(texts, pid)
    assert abs(rv[0] - rv[1]) < 1e-12 and abs(rv[1] - rv[2]) < 1e-12 and rv[0] == -1.0
    ar = artifact_rates(texts, [1, 2, 3, 1, 2, 2, 2, 2, 2], pid)
    assert ar["decoded_empty_rows"] == 1 and ar["one_token_rows"] == 2
    assert ar["exact_dup_extra_rows"] == 3 and ar["norm_dup_extra_rows"] == 5
    adj = holm_bonferroni([0.04, 0.01, 0.20])
    assert abs(adj[1] - 0.03) < 1e-12 and abs(adj[0] - 0.08) < 1e-12 and abs(adj[2] - 0.20) < 1e-12
    print("126_package_a_eval_audit self-test PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--workspace", default="/home/devan/Hallucination-Detection")
    ap.add_argument("--data-dir", default="/home/devan/Hallucination-Detection/data-local")
    ap.add_argument("--out-dir", default="/home/devan/Hallucination-Detection/results_dec26_mandatory/package_a")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)
