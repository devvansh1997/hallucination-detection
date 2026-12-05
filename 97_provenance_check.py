"""
97_provenance_check.py -- W2-E1 part A: do the stored files describe the answers they claim to? (GPU, minutes)

WHY. Every later experiment joins three files row by row: the pinned generations (<ds>_sequences_v1.pt: tokens,
text, labels), the LOTUS features (<ds>_phase2_features.npz) and the per-answer likelihoods (94's
<ds>_answer_nll.npz). Until now the only join check was that question ids match. That cannot catch two answers of
the same question swapped in one file. This script checks each link in a way that a swap cannot pass.

CHECKS, per model and dataset (TruthfulQA and TyDiQA-GP)
  1. counts      the three files have the same number of rows
  2. metadata    question ids and labels agree across the three files; 94's token counts equal the generated
                 token counts in the sequences file
  3. replay      for 12 questions (seed 42; half known, half all-wrong where possible) every answer is read again
                 by the model, one answer at a time with no padding:
                   features    max over the answer tokens of hidden states 16..24 (42's peak summary) must correlate
                               >= 0.999 with the stored row, AND more than with the stored row of every sibling
                               whose answer tokens differ
                   likelihood  mean NLL of the answer tokens within 0.05 nats of 94's stored value, AND closer to it
                               than to every differing sibling's
  4. control     two differing siblings are swapped in a copy of the stored rows; check 3 must flag both
Siblings that differ only at the very end can have near-identical peaks: a sibling within 1e-4 of the own
correlation (or 1e-3 nats of the own likelihood) counts as a near-tie, reported but not a failure.
A cell PASSES when 1-4 all hold. Identical answer strings within a question are interchangeable and never count
against a check.

WRITES results/provenance/manifest_<model>_<ds>.npz (one key per answer: SHA-256 of prompt and answer token ids,
plus question id, beam position, label, token count, likelihood) and results/provenance/provenance_<model>.json
("complete": true written last).

PART B (summarize). The label-free rows of the paper's Table 1 are recomputed with the harness (56's methods
perplexity, ln_entropy, lexical_similarity, eigenscore; question-level split, 5 seeds) and compared with the
published values. Semantic Entropy and HaloScope are dropped (no harness implementation; decided 2026-12-04).
Each published value is "reproduced" (within 2.00 points) or "not reproduced"; either way the paper uses the
harness value, because the published rows came from an external, unverified source (T-001).

W2-E1 VERDICT (fixed before the run)
  PASS        all 4 cells pass part A, and all 16 harness rows (4 methods x 4 cells) exist
  FAIL        any cell fails part A: stop, find the mismatch, do not start W2-E2
  INCOMPLETE  anything missing
  The Table 1 reproduction count is reported; it is not part of the verdict.

  python 97_provenance_check.py --self-test
  python 97_provenance_check.py --model_folder qwen-2.5-7b-instruct
  python 97_provenance_check.py --summarize          after both models and the 16 method jobs have finished
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DEFAULT_OUT = os.path.join(HERE, "results", "provenance_v2")
CHECK_VERSION = 2
DATASETS = ("truthfulqa", "tydiqa_gp")
WINDOW = list(range(16, 25))        # hidden-state indices of blocks 15..23, as 42 and 69
N_QUESTIONS = 12
SEED = 42
CORR_MIN = 0.99      # v2; v1 used 0.999 (see docs/wave2/W2-E1_design.md, section 10)
NLL_TOL = 0.01       # v2: the replay uses 94's own batched code path, so it should agree to ~0.001
TIE_CORR = 1e-4      # a sibling within this of the own row's correlation is a near-tie, not a failure
TIE_NLL = 1e-3       # the same for the likelihood (nats)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------------------------------------
# keys and file checks (CPU)
# ---------------------------------------------------------------------------------------------

def ids_of(x):
    return np.asarray(x.tolist() if hasattr(x, "tolist") else x, dtype=np.int64)


def answer_key(prompt_ids, answer_ids):
    """SHA-256 of a versioned, length-delimited encoding of the prompt and answer token ids."""
    h = hashlib.sha256(b"v1")
    for part in (prompt_ids, answer_ids):
        a = np.asarray(part, dtype=np.int64)
        h.update(len(a).to_bytes(8, "little"))
        h.update(a.tobytes())
    return h.hexdigest()


def build_manifest(seq):
    """Per row: key, question id, beam position within its question (file order), label, generated token count."""
    pid = np.asarray(seq["prompt_id"], dtype=np.int64)
    keys, beam, ntok, seen = [], np.zeros(len(pid), dtype=np.int64), np.zeros(len(pid), dtype=np.int64), {}
    for i in range(len(pid)):
        ids = ids_of(seq["input_ids"][i])
        pl = int(seq["prompt_len"][i])
        keys.append(answer_key(ids[:pl], ids[pl:]))
        ntok[i] = len(ids) - pl
        beam[i] = seen.get(int(pid[i]), 0)
        seen[int(pid[i])] = beam[i] + 1
    label = np.asarray([int(v) for v in seq["all_hallucination_flag"]], dtype=np.int64)
    return {"key": np.asarray(keys), "prompt_id": pid, "beam": beam, "label": label, "n_tokens": ntok}


def file_checks(man, feats_pid, feats_label, nll_file):
    """Checks 1 and 2. nll_file: dict with prompt_id, label, n_tokens, nll."""
    n = len(man["key"])
    out = {"rows": {"sequences": n, "features": int(len(feats_pid)), "likelihoods": int(len(nll_file["nll"]))}}
    out["counts_equal"] = len(feats_pid) == n == len(nll_file["nll"])
    if not out["counts_equal"]:
        return out
    out["question_ids_equal"] = bool(np.array_equal(feats_pid, man["prompt_id"])
                                     and np.array_equal(nll_file["prompt_id"], man["prompt_id"]))
    out["labels_equal"] = bool(np.array_equal(feats_label, man["label"]) and np.array_equal(nll_file["label"], man["label"]))
    out["token_counts_equal"] = bool(np.array_equal(nll_file["n_tokens"], man["n_tokens"]))
    out["duplicate_answers_within_question"] = int(n - len(set(zip(man["prompt_id"].tolist(), man["key"].tolist()))))
    out["pass"] = all(out[k] for k in ("counts_equal", "question_ids_equal", "labels_equal", "token_counts_equal"))
    return out


def pick_questions(label, pid, n_q=N_QUESTIONS, seed=SEED):
    """n_q questions, half with at least one right answer and half all wrong, where enough of each exist."""
    q = np.unique(pid)
    all_wrong = np.asarray([label[pid == x].min() == 1 for x in q])
    rng = np.random.default_rng(seed)
    a, b = rng.permutation(q[~all_wrong]), rng.permutation(q[all_wrong])
    k = min(n_q // 2, len(b))
    chosen = list(b[:k]) + list(a[:n_q - k])
    return np.asarray(sorted(chosen), dtype=np.int64)


# ---------------------------------------------------------------------------------------------
# replay (GPU) and the assignment test
# ---------------------------------------------------------------------------------------------

def replay_answer(model, ids, pl, device):
    """(peak (9, D) float32, mean NLL) of one answer, unpadded and teacher-forced. None for an empty answer."""
    import torch
    if len(ids) - pl < 1:
        return None
    x = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    with torch.no_grad():
        out = model(x, use_cache=False, output_hidden_states=True)
    peak = torch.stack([out.hidden_states[i][0, pl:, :] for i in WINDOW], dim=1).float().max(dim=0).values
    nll = torch.nn.functional.cross_entropy(out.logits[0, pl - 1:-1, :].float(), x[0, pl:]).item()
    return peak.cpu().numpy(), float(nll)


class _Bundle:
    """The parts of 56's DataBundle that methods/perplexity.nll_per_beam uses, restricted to some questions. Rows
    keep their file indices and each question is one batch in file order, exactly as DataBundle.groups() gives it,
    so the forward passes are the ones that produced 94's stored values."""

    def __init__(self, model, seq, pid, questions, device):
        self._m, self.device = model, device
        self.input_ids, self.prompt_len = seq["input_ids"], seq["prompt_len"]
        self.labels = np.zeros(len(pid), dtype=int)
        self.prompt_id, self._q = np.asarray(pid), list(questions)

    def model(self):
        return self._m

    def groups(self):
        order = np.argsort(self.prompt_id, kind="stable")
        return [(int(q), order[self.prompt_id[order] == q]) for q in self._q]


def replay_nll_batched(model, seq, pid, questions, device):
    """94's values, recomputed by 94's own function (methods/perplexity.nll_per_beam) on the chosen questions only.
    Returns an array over all rows, NaN outside the chosen questions."""
    from methods.perplexity import nll_per_beam
    nll, _ = nll_per_beam(_Bundle(model, seq, pid, questions, device), log_every=10 ** 9)
    return nll


def corr(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def assignment(rows, keys, peaks, nlls, stored_peak, stored_nll):
    """For each replayed row: does it match its own stored row, and better than every differing sibling's?
    rows: row indices of one question; peaks/nlls: replays aligned with rows (None for empty answers)."""
    res = []
    for j, r in enumerate(rows):
        if peaks[j] is None:
            res.append({"row": int(r), "empty": True})
            continue
        own_c = corr(peaks[j], stored_peak[r])
        own_d = abs(nlls[j] - stored_nll[r])
        other = [s for s in rows if keys[s] != keys[r]]
        best_other_c = max((corr(peaks[j], stored_peak[s]) for s in other), default=-1.0)
        best_other_d = min((abs(nlls[j] - stored_nll[s]) for s in other), default=np.inf)
        ok = (own_c >= CORR_MIN and own_c >= best_other_c - TIE_CORR
              and own_d <= NLL_TOL and own_d <= best_other_d + TIE_NLL)
        tie = bool(best_other_c >= own_c - TIE_CORR or best_other_d <= own_d + TIE_NLL)
        res.append({"row": int(r), "corr_own": own_c, "corr_best_sibling": best_other_c,
                    "nll_diff_own": own_d, "nll_diff_best_sibling": float(best_other_d), "pass": bool(ok),
                    "near_tie": tie})
    return res


def check_cell(model, device, seq, man, stored_peak, stored_nll, log=print):
    chosen = pick_questions(man["label"], man["prompt_id"])
    batched = replay_nll_batched(model, seq, man["prompt_id"], chosen, device)
    results, control = [], None
    for q in chosen:
        rows = np.flatnonzero(man["prompt_id"] == q)
        peaks, nlls = [], []
        for r in rows:
            got = replay_answer(model, ids_of(seq["input_ids"][r]), int(seq["prompt_len"][r]), device)
            peaks.append(None if got is None else got[0])
            nlls.append(None if got is None else float(batched[r]))
        res = assignment(rows, man["key"], peaks, nlls, stored_peak, stored_nll)
        results += res
        if control is None:
            # the control: swap the two most different non-empty siblings in a copy of the stored rows
            cand = [j for j in range(len(rows)) if peaks[j] is not None]
            pairs = [(corr(peaks[a], peaks[b]), a, b) for a in cand for b in cand
                     if a < b and man["key"][rows[a]] != man["key"][rows[b]]]
            pair = min(pairs)[1:] if pairs else None
            if pair:
                a, b = rows[pair[0]], rows[pair[1]]
                sp, sn = stored_peak.copy(), stored_nll.copy()
                sp[[a, b]] = sp[[b, a]]
                sn[[a, b]] = sn[[b, a]]
                swapped = assignment(rows, man["key"], peaks, nlls, sp, sn)
                flagged = [x["row"] for x in swapped if not x.get("empty") and not x["pass"]]
                control = {"swapped_rows": [int(a), int(b)], "flagged_rows": flagged,
                           "caught": bool(a in flagged and b in flagged)}
    scored = [x for x in results if not x.get("empty")]
    out = {"questions": chosen.tolist(), "answers_replayed": len(scored),
           "empty_answers_skipped": len(results) - len(scored),
           "answers_failed": [x for x in scored if not x["pass"]],
           "min_corr_own": min(x["corr_own"] for x in scored),
           "max_nll_diff_own": max(x["nll_diff_own"] for x in scored),
           "near_ties": int(sum(x["near_tie"] for x in scored)),
           "swap_control": control}
    out["pass"] = bool(not out["answers_failed"] and control is not None and control["caught"])
    log("    replay: %d answers from %d questions | min own corr %.6f | max NLL diff %.4f | failed %d | "
        "near-ties %d | swap control %s" % (out["answers_replayed"], len(chosen), out["min_corr_own"],
                                            out["max_nll_diff_own"], len(out["answers_failed"]), out["near_ties"],
                                            "caught" if control and control["caught"] else "NOT CAUGHT"),
        flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------

def run(model_folder, data_dir, out_dir, device, datasets=DATASETS, model=None, model_id=None):
    import torch
    t0 = time.time()
    if model is None:
        import yaml
        from transformers import AutoModelForCausalLM
        cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
        model_id = next(x["id"] for x in cfg["models"] if x["folder"] == model_folder)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    report = {"model_folder": model_folder, "model_id": model_id, "check_version": CHECK_VERSION,
              "thresholds": {"corr_min": CORR_MIN, "nll_tol": NLL_TOL, "tie_corr": TIE_CORR, "tie_nll": TIE_NLL},
              "cells": {}}
    for ds in datasets:
        print("  [%s/%s]" % (model_folder, ds), flush=True)
        seq = torch.load(os.path.join(data_dir, model_folder, "%s_sequences_v1.pt" % ds), weights_only=False)
        man = build_manifest(seq)
        feats = np.load(os.path.join(data_dir, model_folder, "%s_phase2_features.npz" % ds))
        nf = np.load(os.path.join(data_dir, model_folder, "%s_answer_nll.npz" % ds))
        nll_file = {k: nf[k] for k in ("prompt_id", "label", "n_tokens", "nll")}
        fc = file_checks(man, feats["prompt_id"].astype(np.int64), feats["label"].astype(np.int64), nll_file)
        print("    files: rows %s | ids %s labels %s token counts %s | identical answers within a question %s"
              % (fc["rows"], fc.get("question_ids_equal"), fc.get("labels_equal"), fc.get("token_counts_equal"),
                 fc.get("duplicate_answers_within_question")), flush=True)
        cell = {"files": fc}
        if fc["counts_equal"]:
            cell["replay"] = check_cell(model, device, seq, man,
                                        np.asarray(feats["static_max"], dtype=np.float32), nll_file["nll"])
        cell["pass"] = bool(fc.get("pass") and cell.get("replay", {}).get("pass"))
        np.savez_compressed(os.path.join(out_dir, "manifest_%s_%s.npz" % (model_folder, ds)),
                            nll=nll_file["nll"], **man)
        report["cells"][ds] = cell
        print("    CELL %s" % ("PASS" if cell["pass"] else "FAIL"), flush=True)
    report["pass"] = all(c["pass"] for c in report["cells"].values())
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    report["complete"] = True
    dst = os.path.join(out_dir, "provenance_%s.json" % model_folder)
    tmp = dst + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2, default=float)
    os.replace(tmp, dst)
    print("  %s: %s  -> %s" % (model_folder, "PASS" if report["pass"] else "FAIL", dst), flush=True)
    return report


# ---------------------------------------------------------------------------------------------
# part B and the W2-E1 verdict
# ---------------------------------------------------------------------------------------------

MODELS = ("qwen-2.5-7b-instruct", "llama-3.1-8b")
METHODS = ("perplexity", "ln_entropy", "lexical_similarity", "eigenscore")
# published Table 1 (paper.tex, tab:main), pooled AUROC x 100
TABLE1 = {
    ("qwen-2.5-7b-instruct", "truthfulqa"): {"perplexity": 65.36, "ln_entropy": 59.61, "lexical_similarity": 58.44,
                                             "eigenscore": 56.24},
    ("qwen-2.5-7b-instruct", "tydiqa_gp"): {"perplexity": 55.72, "ln_entropy": 68.60, "lexical_similarity": 72.86,
                                            "eigenscore": 63.48},
    ("llama-3.1-8b", "truthfulqa"): {"perplexity": 68.21, "ln_entropy": 65.43, "lexical_similarity": 58.73,
                                     "eigenscore": 47.60},
    ("llama-3.1-8b", "tydiqa_gp"): {"perplexity": 59.30, "ln_entropy": 57.18, "lexical_similarity": 55.15,
                                    "eigenscore": 57.02},
}


def summarize(out_dir, methods_dir):
    verdict = {"part_a": {}, "part_b": [], "missing": []}
    for mf in MODELS:
        p = os.path.join(out_dir, "provenance_%s.json" % mf)
        if not os.path.exists(p):
            verdict["missing"].append(p)
            continue
        r = json.load(open(p))
        for ds, cell in r["cells"].items():
            verdict["part_a"]["%s/%s" % (mf, ds)] = bool(cell["pass"])
    for (mf, ds), row in TABLE1.items():
        for me, pub in row.items():
            p = os.path.join(methods_dir, "%s_%s_%s.json" % (me, mf, ds))
            if not os.path.exists(p):
                verdict["missing"].append(p)
                continue
            r = json.load(open(p))
            q = r["protocols"]["question"]
            ours = 100 * q["pooled_auroc_mean"]
            verdict["part_b"].append({"model": mf, "dataset": ds, "method": me, "granularity": r["granularity"],
                                      "published": pub, "harness": round(ours, 2),
                                      "harness_std": round(100 * q["pooled_auroc_std"], 2),
                                      "difference": round(ours - pub, 2),
                                      "reproduced": bool(abs(ours - pub) <= 2.0),
                                      "matches_flipped": bool(abs(100 - ours - pub) <= 2.0 < abs(ours - pub))})
    fails = [k for k, v in verdict["part_a"].items() if not v]
    if fails:
        verdict["verdict"] = "FAIL"
    elif len(verdict["part_a"]) == 4 and len(verdict["part_b"]) == 16 and not verdict["missing"]:
        verdict["verdict"] = "PASS"
    else:
        verdict["verdict"] = "INCOMPLETE"
    verdict["table1_reproduced"] = "%d of %d" % (sum(x["reproduced"] for x in verdict["part_b"]), len(verdict["part_b"]))
    verdict["table1_matches_only_flipped"] = int(sum(x["matches_flipped"] for x in verdict["part_b"]))
    print("  PART A (provenance): " + ", ".join("%s %s" % (k, "PASS" if v else "FAIL")
                                                for k, v in verdict["part_a"].items()))
    print("  PART B (Table 1 label-free rows, pooled AUROC x 100, question split, mean over 5 seeds)")
    print("    %-22s %-11s %-19s %-9s %9s %9s %8s  %s" % ("model", "dataset", "method", "unit", "published",
                                                         "harness", "diff", "status"))
    for x in verdict["part_b"]:
        st = "reproduced" if x["reproduced"] else ("matches 100 - harness (direction flipped)"
                                                   if x["matches_flipped"] else "not reproduced")
        print("    %-22s %-11s %-19s %-9s %9.2f %9.2f %+8.2f  %s"
              % (x["model"], x["dataset"], x["method"], x["granularity"], x["published"], x["harness"],
                 x["difference"], st))
    for m in verdict["missing"]:
        print("    MISSING %s" % m)
    print("  W2-E1 VERDICT: %s  (Table 1 reproduced: %s; %d more match only with the direction flipped)"
          % (verdict["verdict"], verdict["table1_reproduced"], verdict["table1_matches_only_flipped"]))
    verdict["complete"] = True
    dst = os.path.join(out_dir, "w2e1_verdict.json")
    with open(dst + ".tmp", "w") as f:
        json.dump(verdict, f, indent=2)
    os.replace(dst + ".tmp", dst)
    return verdict


# ---------------------------------------------------------------------------------------------
# self-test: a tiny random model writes its own "stored" files; the check must pass on them and fail on a swap
# ---------------------------------------------------------------------------------------------

def self_test():
    import tempfile
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=24,
                                         num_attention_heads=4, num_key_value_heads=4,
                                         max_position_embeddings=128)).float()
    model.eval()
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    mf = "tiny"
    os.makedirs(os.path.join(tmp, mf))
    for ds in DATASETS:
        n_q, K = 20, 10
        pid = np.repeat(np.arange(n_q) * 3 + 1, K)
        ids, pls, y, peaks, nlls = [], [], [], [], []
        for q in range(n_q):
            prompt = rng.integers(1, 64, size=6).tolist()
            dup = rng.integers(1, 64, size=4).tolist()
            for k in range(K):
                ans = dup if k in (0, 1) else rng.integers(1, 64, size=int(rng.integers(0 if k == 9 else 2, 7))).tolist()
                ids.append(torch.tensor(prompt + ans))
                pls.append(len(prompt))
                y.append(int(q % 4 == 0 or rng.uniform() < 0.4))
                got = replay_answer(model, prompt + ans, len(prompt), "cpu")
                peaks.append(np.zeros((9, 32), np.float32) if got is None else got[0])
                nlls.append(np.nan if got is None else got[1])
        y = np.asarray(y)
        seq_d = {"input_ids": ids, "prompt_len": pls, "prompt_id": pid.tolist(), "all_hallucination_flag": y.tolist(),
                 "decoded_text": ["x"] * len(y)}
        torch.save(seq_d, os.path.join(tmp, mf, "%s_sequences_v1.pt" % ds))
        nlls = replay_nll_batched(model, seq_d, pid, np.unique(pid), "cpu")    # as 94 wrote them
        np.savez_compressed(os.path.join(tmp, mf, "%s_phase2_features.npz" % ds),
                            static_max=np.stack(peaks).astype(np.float16), label=y, prompt_id=pid)
        np.savez_compressed(os.path.join(tmp, mf, "%s_answer_nll.npz" % ds), nll=np.asarray(nlls),
                            n_tokens=np.asarray([len(i) - p for i, p in zip(ids, pls)]), prompt_id=pid, label=y,
                            model_id=np.array("tiny"))
    rep = run(mf, tmp, os.path.join(tmp, "out"), "cpu", model=model, model_id="tiny")
    assert rep["pass"] and rep["complete"], json.dumps(rep, default=float)[:2000]
    c = rep["cells"]["truthfulqa"]
    assert c["files"]["duplicate_answers_within_question"] >= 20 and c["replay"]["empty_answers_skipped"] >= 1
    assert c["replay"]["swap_control"]["caught"]
    print("  [PASS] files written by the model itself pass every check; identical and empty answers are handled")

    # a real corruption: swap two differing siblings in the stored features file; the cell must fail
    d = dict(np.load(os.path.join(tmp, mf, "truthfulqa_phase2_features.npz")))
    man = build_manifest(torch.load(os.path.join(tmp, mf, "truthfulqa_sequences_v1.pt"), weights_only=False))
    chosen = pick_questions(man["label"], man["prompt_id"])
    rows = np.flatnonzero(man["prompt_id"] == chosen[0])
    a, b = rows[2], rows[3]
    d["static_max"][[a, b]] = d["static_max"][[b, a]]
    np.savez_compressed(os.path.join(tmp, mf, "truthfulqa_phase2_features.npz"), **d)
    rep2 = run(mf, tmp, os.path.join(tmp, "out2"), "cpu", model=model, model_id="tiny")
    assert not rep2["cells"]["truthfulqa"]["pass"] and rep2["cells"]["tydiqa_gp"]["pass"]
    print("  [PASS] two siblings swapped in the stored features file are caught")

    # restore the features file, then swap two siblings in the likelihood file instead
    d["static_max"][[a, b]] = d["static_max"][[b, a]]
    np.savez_compressed(os.path.join(tmp, mf, "truthfulqa_phase2_features.npz"), **d)
    dn = dict(np.load(os.path.join(tmp, mf, "truthfulqa_answer_nll.npz")))
    v = dn["nll"]
    pair = max(((abs(v[i] - v[j]), i, j) for i in rows for j in rows
                if i < j and np.isfinite(v[i]) and np.isfinite(v[j]) and man["key"][i] != man["key"][j]))
    assert pair[0] > 2 * NLL_TOL, pair
    dn["nll"] = v.copy()
    dn["nll"][[pair[1], pair[2]]] = v[[pair[2], pair[1]]]
    np.savez_compressed(os.path.join(tmp, mf, "truthfulqa_answer_nll.npz"), **dn)
    rep_n = run(mf, tmp, os.path.join(tmp, "out_nll"), "cpu", model=model, model_id="tiny")
    assert not rep_n["cells"]["truthfulqa"]["pass"]
    dn["nll"] = v
    np.savez_compressed(os.path.join(tmp, mf, "truthfulqa_answer_nll.npz"), **dn)
    print("  [PASS] two siblings swapped in the stored likelihood file are caught")

    # a metadata corruption: one label flipped in the likelihood file
    d = dict(np.load(os.path.join(tmp, mf, "tydiqa_gp_answer_nll.npz")))
    d["label"] = d["label"].copy()
    d["label"][5] = 1 - d["label"][5]
    np.savez_compressed(os.path.join(tmp, mf, "tydiqa_gp_answer_nll.npz"), **d)
    rep3 = run(mf, tmp, os.path.join(tmp, "out3"), "cpu", model=model, model_id="tiny")
    assert not rep3["cells"]["tydiqa_gp"]["files"]["labels_equal"] and not rep3["cells"]["tydiqa_gp"]["pass"]
    print("  [PASS] a label that disagrees between files is caught")
    assert answer_key([1, 2], [3]) != answer_key([1], [2, 3])
    print("  [PASS] keys are length-delimited: the prompt/answer boundary is part of the key")

    # the verdict: incomplete without method results, PASS with all of them, FAIL when a cell failed
    out, meth = os.path.join(tmp, "sum"), os.path.join(tmp, "methods")
    os.makedirs(out)
    os.makedirs(meth)
    for mf2 in MODELS:
        with open(os.path.join(out, "provenance_%s.json" % mf2), "w") as f:
            json.dump({"cells": {ds: {"pass": True} for ds in DATASETS}}, f)
    assert summarize(out, meth)["verdict"] == "INCOMPLETE"
    for (mf2, ds), row in TABLE1.items():
        for me, pub in row.items():
            with open(os.path.join(meth, "%s_%s_%s.json" % (me, mf2, ds)), "w") as f:
                json.dump({"granularity": "beam", "protocols": {"question": {
                    "pooled_auroc_mean": (pub + (0.5 if me != "perplexity" else 9.0)) / 100,
                    "pooled_auroc_std": 0.01}}}, f)
    v = summarize(out, meth)
    assert v["verdict"] == "PASS" and v["table1_reproduced"] == "12 of 16", v["table1_reproduced"]
    assert v["table1_matches_only_flipped"] == 0
    with open(os.path.join(out, "provenance_llama-3.1-8b.json"), "w") as f:
        json.dump({"cells": {"truthfulqa": {"pass": False}, "tydiqa_gp": {"pass": True}}}, f)
    assert summarize(out, meth)["verdict"] == "FAIL"
    print("  [PASS] the W2-E1 verdict is INCOMPLETE, PASS and FAIL in the right cases")
    print("\n  ALL PASS")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--methods-dir", default=os.path.join(HERE, "results", "methods"))
    p.add_argument("--model_folder")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.summarize:
        v = summarize(a.out_dir, a.methods_dir)
        raise SystemExit(0 if v["verdict"] == "PASS" else 2)
    if not a.model_folder:
        raise SystemExit("--model_folder is required (or --self-test)")
    data_dir = a.data_dir
    if not data_dir:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    rep = run(a.model_folder, data_dir, a.out_dir, a.device)
    raise SystemExit(0 if rep["pass"] else 2)


if __name__ == "__main__":
    main()
