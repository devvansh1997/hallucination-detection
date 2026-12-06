"""
97_provenance_check.py -- W2-E1 part A: do the stored files describe the answers they claim to? (GPU, ~30 min/model)

WHY. Every later experiment joins three files row by row: the pinned generations (<ds>_sequences_v1.pt: token ids,
prompt length, decoded text, labels), the LOTUS features (<ds>_phase2_features.npz) and the per-answer
likelihoods (94's <ds>_answer_nll.npz). A question-id match cannot catch two answers of the same question swapped
in one file. This script checks every link on EVERY row, in a way that a swap cannot pass.

CHECK VERSION 3 (2026-12-05; versions 1 and 2 and the audit that led here: docs/wave2/W2-E1_design.md, 10-12)

CHECKS, per model and dataset (TruthfulQA and TyDiQA-GP), all on every row
  1. counts      the three files have the same number of rows
  2. metadata    question ids and labels agree across the three files; 94's token counts equal the generated
                 token counts; features have shape (N, 9, D) and are finite; a likelihood is finite exactly
                 when the answer has tokens
  3. text        the stored decoded_text equals tokenizer.decode(answer ids, skip_special_tokens=True).strip(),
                 which is how 39 wrote it; and the ten answers of a question share one prompt (same prompt ids)
  4. features    every non-empty answer is read again by the model, alone and unpadded; its peak summary (max
                 over answer tokens of hidden states 16..24, as 42) must correlate at least as well with its own
                 stored row as with any differing sibling's (near-tie band 1e-4), and >= 0.98 (a sanity floor;
                 the sibling comparison is the evidence)
  5. likelihood  every question is read again through methods/perplexity.nll_per_beam, the function that wrote
                 94's file, with the same batches; each answer must be within 1e-4 nats of its stored value
  6. controls    on a copy of the stored rows, each channel alone must catch a corruption that check 1-5 is meant
                 to catch: (a) features: the differing sibling pair with the smallest margin above the near-tie
                 band is swapped; (b) likelihood: the differing sibling pair with the smallest gap above 2e-4
                 nats is swapped, and one value is shifted by 5e-4; (c) text: two differing texts are swapped.
                 Every control must flag the rows it corrupted.
Identical answers within a question are interchangeable and never count against a check. Empty answers have no
tokens: they are checked for text and metadata, skipped by 4 and 5, and never used as a sibling.
A cell PASSES when 1-6 all hold on every row.

WRITES results/provenance_v3/
  manifest_<model>_<ds>.npz   per row: key (SHA-256 of length-delimited prompt and answer token ids), text_key
                              (SHA-256 of the decoded text), question id, beam position, label, token count,
                              stored likelihood
  replay_<model>_<ds>.npz     per row: own and best-sibling correlation, replayed likelihood
  provenance_<model>.json     per cell results, check version, this script's SHA-256, SHA-256 of the three input
                              files, GPU name; "complete": true written last

PART B (summarize). The label-free rows of the paper's Table 1 are recomputed with the harness (56's methods
perplexity, ln_entropy, lexical_similarity, eigenscore; question-level split, 5 seeds) and compared with the
published values. "reproduced" means within 2.00 points; values that match only 100 minus the harness value are
flagged as direction-flipped. Either way the paper uses the harness value with the direction fixed by the
method's definition.

W2-E1 VERDICT (fixed before the run)
  PASS        all 4 cells pass part A under check version 3 with this script, every row covered, and all 16
              harness rows exist and describe the files they are named after
  FAIL        any cell fails part A: stop, find the mismatch, do not start W2-E2
  INCOMPLETE  anything missing, stale or from another script version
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
DEFAULT_OUT = os.path.join(HERE, "results", "provenance_v3")
CHECK_VERSION = 3
DATASETS = ("truthfulqa", "tydiqa_gp")
WINDOW = list(range(16, 25))        # hidden-state indices of blocks 15..23, as 42 and 69
CORR_MIN = 0.98      # sanity floor only (set before run 3; runs 1-2 never saw below 0.996); the sibling comparison is the evidence
NLL_TOL = 1e-4       # the replay runs 94's own function on the same batches; run 2 agreed to 0.0000
TIE_CORR = 1e-4      # a differing sibling within this of the own row's correlation is a near-tie, not a failure
NLL_CONTROL_GAP = 2e-4   # the likelihood swap control uses a pair whose stored values differ by more than this
NLL_SHIFT = 5e-4         # the single-value likelihood control shifts one stored value by this


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


SCRIPT_SHA256 = sha256_file(os.path.abspath(__file__))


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


def text_key(text):
    return hashlib.sha256(b"t1" + text.encode("utf-8")).hexdigest()


def build_manifest(seq):
    """Per row: key, text key, question id, beam position within its question (file order), label, token count."""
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
    texts = seq.get("decoded_text")
    tk = [text_key(t) if isinstance(t, str) else "" for t in (texts if texts is not None else [None] * len(pid))]
    return {"key": np.asarray(keys), "text_key": np.asarray(tk), "prompt_id": pid, "beam": beam, "label": label,
            "n_tokens": ntok}


def decode_variants(tokenizer, answer_ids):
    """The answer text as 39 wrote it: decode(skip_special_tokens=True).strip(). transformers changed the default
    of clean_up_tokenization_spaces between versions, so both settings are tried; either may reproduce the file."""
    out = []
    for cu in (None, False, True):
        try:
            kw = {} if cu is None else {"clean_up_tokenization_spaces": cu}
            t = tokenizer.decode(answer_ids, skip_special_tokens=True, **kw).strip()
        except TypeError:
            continue
        if t not in out:
            out.append(t)
    return out


def text_checks(seq, tokenizer, texts=None):
    """Check 3 on every row. Returns the rows whose stored text differs from the decoded answer, and the questions
    whose answers do not share one prompt."""
    texts = seq.get("decoded_text") if texts is None else texts
    pid = np.asarray(seq["prompt_id"], dtype=np.int64)
    bad_text, prompts = [], {}
    if texts is None or len(texts) != len(pid):
        return {"text_present": False, "text_mismatch_rows": [], "prompt_mismatch_questions": [], "pass": False}
    bad_prompt, examples, ws_only = set(), [], 0
    for i in range(len(pid)):
        ids = ids_of(seq["input_ids"][i])
        pl = int(seq["prompt_len"][i])
        got = decode_variants(tokenizer, ids[pl:].tolist())
        if texts[i] not in got:
            bad_text.append(i)
            ws_only += any(" ".join(g.split()) == " ".join(texts[i].split()) for g in got)
            if len(examples) < 5:
                examples.append({"row": i, "stored": texts[i][:120], "decoded": got[0][:120]})
        p = prompts.setdefault(int(pid[i]), ids[:pl])
        if len(p) != pl or not np.array_equal(p, ids[:pl]):
            bad_prompt.add(int(pid[i]))
    return {"text_present": True, "text_mismatch_rows": bad_text, "prompt_mismatch_questions": sorted(bad_prompt),
            "mismatch_whitespace_only": int(ws_only), "mismatch_examples": examples,
            "pass": not bad_text and not bad_prompt}


def file_checks(man, feats_pid, feats_label, feats_peak, nll_file):
    """Checks 1 and 2. nll_file: dict with prompt_id, label, n_tokens, nll."""
    n = len(man["key"])
    out = {"rows": {"sequences": n, "features": int(len(feats_pid)), "likelihoods": int(len(nll_file["nll"]))}}
    out["counts_equal"] = len(feats_pid) == n == len(nll_file["nll"]) == len(feats_peak)
    if not out["counts_equal"]:
        out["pass"] = False
        return out
    out["question_ids_equal"] = bool(np.array_equal(feats_pid, man["prompt_id"])
                                     and np.array_equal(nll_file["prompt_id"], man["prompt_id"]))
    out["labels_equal"] = bool(np.array_equal(feats_label, man["label"]) and np.array_equal(nll_file["label"], man["label"]))
    out["token_counts_equal"] = bool(np.array_equal(nll_file["n_tokens"], man["n_tokens"]))
    nonempty = man["n_tokens"] > 0
    out["features_shape"] = list(feats_peak.shape)
    out["features_ok"] = bool(feats_peak.ndim == 3 and feats_peak.shape[1] == len(WINDOW)
                              and np.isfinite(feats_peak[nonempty]).all())
    out["likelihoods_ok"] = bool(np.array_equal(np.isfinite(nll_file["nll"]), nonempty))
    out["empty_answers"] = int((~nonempty).sum())
    out["duplicate_answers_within_question"] = int(n - len(set(zip(man["prompt_id"].tolist(), man["key"].tolist()))))
    out["pass"] = all(out[k] for k in ("counts_equal", "question_ids_equal", "labels_equal", "token_counts_equal",
                                       "features_ok", "likelihoods_ok"))
    return out


# ---------------------------------------------------------------------------------------------
# replay (GPU)
# ---------------------------------------------------------------------------------------------

def replay_answer(model, ids, pl, device):
    """Peak (9, D) float32 of one answer, unpadded and teacher-forced. None for an empty answer."""
    import torch
    if len(ids) - pl < 1:
        return None
    x = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    with torch.no_grad():
        out = model(x, use_cache=False, output_hidden_states=True)
    peak = torch.stack([out.hidden_states[i][0, pl:, :] for i in WINDOW], dim=1).float().max(dim=0).values
    return peak.cpu().numpy()


class _Bundle:
    """The parts of 56's DataBundle that methods/perplexity.nll_per_beam uses. Rows keep their file indices and
    each question is one batch in file order, exactly as DataBundle.groups() gives it, so the forward passes are
    the ones that produced 94's stored values."""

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
    """94's values, recomputed by 94's own function (methods/perplexity.nll_per_beam). NaN for empty answers."""
    from methods.perplexity import nll_per_beam
    nll, _ = nll_per_beam(_Bundle(model, seq, pid, questions, device), log_every=10 ** 9)
    return nll


def corr(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------------------------
# the assignment tests (pure functions of replayed and stored values, so the controls reuse them)
# ---------------------------------------------------------------------------------------------

def feature_assignment(rows, keys, peaks, stored_peak):
    """Per non-empty row of one question: own correlation, best differing non-empty sibling's, pass, near-tie.
    peaks[j] is None for an empty answer; empty answers are never siblings."""
    res = {}
    live = [j for j in range(len(rows)) if peaks[j] is not None]
    for j in live:
        r = rows[j]
        own = corr(peaks[j], stored_peak[r])
        other = [corr(peaks[j], stored_peak[rows[m]]) for m in live if keys[rows[m]] != keys[r]]
        best = max(other) if other else -1.0
        res[int(r)] = {"corr_own": own, "corr_best_sibling": best,
                       "pass": bool(own >= CORR_MIN and own >= best - TIE_CORR),
                       "near_tie": bool(best >= own - TIE_CORR)}
    return res


def nll_assignment(replayed, stored, nonempty):
    """Per row: |replayed - stored| <= NLL_TOL for every non-empty answer."""
    d = np.abs(replayed - stored)
    ok = np.where(nonempty, d <= NLL_TOL, True)
    return d, ok


def check_cell(model, tokenizer, device, seq, man, stored_peak, stored_nll, log=print):
    pid, keys = man["prompt_id"], man["key"]
    nonempty = man["n_tokens"] > 0
    questions = np.unique(pid)
    n = len(pid)

    # check 3: text and prompts, every row
    tc = text_checks(seq, tokenizer)

    # check 5: likelihood, every row, 94's own function and batches
    t0 = time.time()
    rep_nll = replay_nll_batched(model, seq, pid, questions, device)
    nll_d, nll_ok = nll_assignment(rep_nll, stored_nll, nonempty)
    t_nll = time.time() - t0

    # check 4: features, every non-empty row, alone and unpadded
    t0 = time.time()
    corr_own, corr_sib = np.full(n, np.nan), np.full(n, np.nan)
    feat_fail, feat_ties = [], 0
    hard = None          # (margin, question rows, peaks, a, b) for the feature control
    for q in questions:
        rows = np.flatnonzero(pid == q)
        peaks = [replay_answer(model, ids_of(seq["input_ids"][r]), int(seq["prompt_len"][r]), device) for r in rows]
        fa = feature_assignment(rows, keys, peaks, stored_peak)
        for r, x in fa.items():
            corr_own[r], corr_sib[r] = x["corr_own"], x["corr_best_sibling"]
            feat_ties += x["near_tie"]
            if not x["pass"]:
                feat_fail.append({"row": r, "corr_own": x["corr_own"], "corr_best_sibling": x["corr_best_sibling"]})
        live = [j for j in range(len(rows)) if peaks[j] is not None]
        for ia in live:
            for ib in live:
                if ia >= ib or keys[rows[ia]] == keys[rows[ib]]:
                    continue
                ma = corr(peaks[ia], stored_peak[rows[ia]]) - corr(peaks[ia], stored_peak[rows[ib]])
                mb = corr(peaks[ib], stored_peak[rows[ib]]) - corr(peaks[ib], stored_peak[rows[ia]])
                m = min(ma, mb)
                if m > TIE_CORR and (hard is None or m < hard[0]):
                    hard = (m, rows, peaks, rows[ia], rows[ib])
    t_feat = time.time() - t0

    # check 6: one control per channel, on copies of the stored rows
    controls = {}
    if hard is not None:
        m, rows, peaks, a, b = hard
        sp = stored_peak.copy()
        sp[[a, b]] = sp[[b, a]]
        fa = feature_assignment(rows, keys, peaks, sp)
        controls["features_swap"] = {"rows": [int(a), int(b)], "margin": float(m),
                                     "caught": bool(not fa[int(a)]["pass"] and not fa[int(b)]["pass"])}
    else:
        controls["features_swap"] = {"caught": False, "reason": "no differing pair above the near-tie band"}
    best = None
    for q in questions:
        rows = [r for r in np.flatnonzero(pid == q) if nonempty[r]]
        for ia in range(len(rows)):
            for ib in range(ia + 1, len(rows)):
                a, b = rows[ia], rows[ib]
                g = abs(stored_nll[a] - stored_nll[b])
                if keys[a] != keys[b] and g > NLL_CONTROL_GAP and (best is None or g < best[0]):
                    best = (g, a, b)
    if best is not None:
        g, a, b = best
        sn = stored_nll.copy()
        sn[[a, b]] = sn[[b, a]]
        _, ok = nll_assignment(rep_nll, sn, nonempty)
        controls["likelihood_swap"] = {"rows": [int(a), int(b)], "gap": float(g),
                                       "caught": bool(not ok[a] and not ok[b])}
        sn = stored_nll.copy()
        sn[a] += NLL_SHIFT
        _, ok = nll_assignment(rep_nll, sn, nonempty)
        controls["likelihood_shift"] = {"row": int(a), "shift": NLL_SHIFT, "caught": bool(not ok[a])}
    else:
        controls["likelihood_swap"] = controls["likelihood_shift"] = {"caught": False, "reason": "no usable pair"}
    texts = list(seq["decoded_text"]) if tc["text_present"] else None
    pair = None
    if texts is not None:
        for q in questions:
            rows = np.flatnonzero(pid == q)
            for ia in range(len(rows)):
                for ib in range(ia + 1, len(rows)):
                    if texts[rows[ia]] != texts[rows[ib]]:
                        pair = (rows[ia], rows[ib])
                        break
                if pair:
                    break
            if pair:
                break
    if pair is not None:
        a, b = pair
        sw = list(texts)
        sw[a], sw[b] = sw[b], sw[a]
        t2 = text_checks(seq, tokenizer, texts=sw)
        controls["text_swap"] = {"rows": [int(a), int(b)],
                                 "caught": bool(a in t2["text_mismatch_rows"] and b in t2["text_mismatch_rows"])}
    else:
        controls["text_swap"] = {"caught": False, "reason": "no question with two different texts"}

    live = nonempty & np.isfinite(corr_own)
    margin = corr_own[live] - corr_sib[live]
    margin = margin[np.isfinite(margin) & (corr_sib[live] > -1.0)]
    nll_sib_within_tol = 0
    for q in questions:
        rows = [r for r in np.flatnonzero(pid == q) if nonempty[r]]
        for r in rows:
            if any(keys[s] != keys[r] and abs(stored_nll[s] - stored_nll[r]) <= NLL_TOL for s in rows):
                nll_sib_within_tol += 1
    out = {
        "rows": n, "questions": int(len(questions)), "empty_answers": int((~nonempty).sum()),
        "text": {"mismatch_rows": tc["text_mismatch_rows"][:50], "n_mismatch": len(tc["text_mismatch_rows"]),
                 "mismatch_whitespace_only": tc.get("mismatch_whitespace_only"),
                 "mismatch_examples": tc.get("mismatch_examples"),
                 "prompt_mismatch_questions": tc["prompt_mismatch_questions"], "pass": tc["pass"]},
        "likelihood": {"rows_replayed": int(nonempty.sum()), "max_diff": float(np.nanmax(nll_d[nonempty])),
                       "n_fail": int((~nll_ok).sum()), "fail_rows": np.flatnonzero(~nll_ok)[:50].tolist(),
                       "rows_with_a_differing_sibling_within_tol": int(nll_sib_within_tol),
                       "seconds": round(t_nll, 1), "pass": bool(nll_ok.all())},
        "features": {"rows_replayed": int(np.isfinite(corr_own).sum()), "n_fail": len(feat_fail),
                     "fail_rows": feat_fail[:50], "min_corr_own": float(np.nanmin(corr_own)),
                     "near_ties": int(feat_ties),
                     "margin_own_minus_best_sibling": {"min": float(margin.min()) if len(margin) else None,
                                                       "median": float(np.median(margin)) if len(margin) else None,
                                                       "n": int(len(margin))},
                     "seconds": round(t_feat, 1), "pass": not feat_fail},
        "controls": controls,
    }
    out["coverage_complete"] = bool(out["features"]["rows_replayed"] == out["likelihood"]["rows_replayed"]
                                    == int(nonempty.sum()))
    out["pass"] = bool(tc["pass"] and out["likelihood"]["pass"] and out["features"]["pass"]
                       and out["coverage_complete"] and all(c["caught"] for c in controls.values()))
    log("    text: %d mismatches, %d questions with differing prompts | likelihood: %d rows, max diff %.2e, %d fail "
        "| features: %d rows, min own corr %.6f, min margin %s, %d fail, %d near-ties | controls: %s"
        % (out["text"]["n_mismatch"], len(tc["prompt_mismatch_questions"]), out["likelihood"]["rows_replayed"],
           out["likelihood"]["max_diff"], out["likelihood"]["n_fail"], out["features"]["rows_replayed"],
           out["features"]["min_corr_own"], out["features"]["margin_own_minus_best_sibling"]["min"],
           out["features"]["n_fail"], out["features"]["near_ties"],
           ", ".join("%s %s" % (k, "caught" if v["caught"] else "NOT CAUGHT") for k, v in controls.items())),
        flush=True)
    return out, {"corr_own": corr_own, "corr_best_sibling": corr_sib, "nll_replay": rep_nll}


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------

def run(model_folder, data_dir, out_dir, device, datasets=DATASETS, model=None, tokenizer=None, model_id=None):
    import torch
    t0 = time.time()
    if model is None:
        import yaml
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
        model_id = next(x["id"] for x in cfg["models"] if x["folder"] == model_folder)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    report = {"model_folder": model_folder, "model_id": model_id, "check_version": CHECK_VERSION,
              "script_sha256": SCRIPT_SHA256,
              "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
              "thresholds": {"corr_min": CORR_MIN, "nll_tol": NLL_TOL, "tie_corr": TIE_CORR,
                             "nll_control_gap": NLL_CONTROL_GAP, "nll_shift": NLL_SHIFT},
              "cells": {}}
    for ds in datasets:
        print("  [%s/%s]" % (model_folder, ds), flush=True)
        paths = {k: os.path.join(data_dir, model_folder, "%s_%s" % (ds, f)) for k, f in
                 (("sequences", "sequences_v1.pt"), ("features", "phase2_features.npz"),
                  ("likelihoods", "answer_nll.npz"))}
        seq = torch.load(paths["sequences"], weights_only=False)
        man = build_manifest(seq)
        feats = np.load(paths["features"])
        peak = np.asarray(feats["static_max"], dtype=np.float32)
        nf = np.load(paths["likelihoods"])
        nll_file = {k: nf[k] for k in ("prompt_id", "label", "n_tokens", "nll")}
        fc = file_checks(man, feats["prompt_id"].astype(np.int64), feats["label"].astype(np.int64), peak, nll_file)
        print("    files: rows %s | ids %s labels %s token counts %s features %s likelihoods %s | empty %s | "
              "identical answers within a question %s"
              % (fc["rows"], fc.get("question_ids_equal"), fc.get("labels_equal"), fc.get("token_counts_equal"),
                 fc.get("features_ok"), fc.get("likelihoods_ok"), fc.get("empty_answers"),
                 fc.get("duplicate_answers_within_question")), flush=True)
        cell = {"inputs_sha256": {k: sha256_file(p) for k, p in paths.items()}, "files": fc}
        if fc["counts_equal"]:
            cell["replay"], per_row = check_cell(model, tokenizer, device, seq, man, peak, nll_file["nll"])
            np.savez_compressed(os.path.join(out_dir, "replay_%s_%s.npz" % (model_folder, ds)),
                                prompt_id=man["prompt_id"], **per_row)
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
# the direction each harness method scores in (checked against methods/*.py by all three W2-E1 auditors)
DIRECTION = {"perplexity": "higher mean answer NLL = hallucination",
             "ln_entropy": "higher mean length-normalised NLL over the K answers = hallucination",
             "lexical_similarity": "lower mean pairwise ROUGE-L = hallucination (similarity is negated)",
             "eigenscore": "higher log-determinant of the answer-embedding covariance = hallucination"}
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
    verdict = {"check_version": CHECK_VERSION, "script_sha256": SCRIPT_SHA256, "part_a": {}, "part_b": [],
               "missing": [], "stale": []}
    rows_of = {}
    for mf in MODELS:
        p = os.path.join(out_dir, "provenance_%s.json" % mf)
        if not os.path.exists(p):
            verdict["missing"].append(p)
            continue
        r = json.load(open(p))
        if r.get("complete") is not True or r.get("check_version") != CHECK_VERSION \
                or r.get("script_sha256") != SCRIPT_SHA256:
            verdict["stale"].append("%s (complete %s, version %s, script %s)"
                                    % (p, r.get("complete"), r.get("check_version"),
                                       "same" if r.get("script_sha256") == SCRIPT_SHA256 else "different"))
            continue
        for ds in DATASETS:
            cell = r["cells"].get(ds)
            if cell is None:
                verdict["missing"].append("%s: cell %s" % (p, ds))
                continue
            verdict["part_a"]["%s/%s" % (mf, ds)] = bool(cell["pass"] and cell["replay"]["coverage_complete"])
            rows_of[(mf, ds)] = cell["files"]["rows"]["sequences"]
    for (mf, ds), row in TABLE1.items():
        for me, pub in row.items():
            p = os.path.join(methods_dir, "%s_%s_%s.json" % (me, mf, ds))
            if not os.path.exists(p):
                verdict["missing"].append(p)
                continue
            r = json.load(open(p))
            if (r.get("method"), r.get("model_folder"), r.get("dataset")) != (me, mf, ds) or \
                    ((mf, ds) in rows_of and r.get("n_beams") != rows_of[(mf, ds)]):
                verdict["stale"].append("%s (describes %s/%s/%s, %s rows)" % (p, r.get("method"), r.get("model_folder"),
                                                                             r.get("dataset"), r.get("n_beams")))
                continue
            q = r["protocols"]["question"]
            ours, sd = 100 * q["pooled_auroc_mean"], 100 * q["pooled_auroc_std"]
            diff = ours - pub
            verdict["part_b"].append({"model": mf, "dataset": ds, "method": me, "granularity": r["granularity"],
                                      "direction": DIRECTION[me], "published": pub, "harness": round(ours, 2),
                                      "harness_std": round(sd, 2), "difference": round(diff, 2),
                                      "reproduced": bool(abs(diff) <= 2.0),
                                      "matches_flipped": bool(abs(100 - ours - pub) <= 2.0 < abs(diff)),
                                      "near_miss": bool(2.0 < abs(diff) <= 2.0 + sd)})
    fails = [k for k, v in verdict["part_a"].items() if not v]
    if fails:
        verdict["verdict"] = "FAIL"
    elif len(verdict["part_a"]) == 4 and len(verdict["part_b"]) == 16 and not verdict["missing"] \
            and not verdict["stale"]:
        verdict["verdict"] = "PASS"
    else:
        verdict["verdict"] = "INCOMPLETE"
    verdict["table1_reproduced"] = "%d of %d" % (sum(x["reproduced"] for x in verdict["part_b"]), len(verdict["part_b"]))
    verdict["table1_matches_only_flipped"] = int(sum(x["matches_flipped"] for x in verdict["part_b"]))
    verdict["table1_near_miss"] = int(sum(x["near_miss"] and not x["matches_flipped"] for x in verdict["part_b"]))
    print("  PART A (provenance, check version %d): " % CHECK_VERSION
          + ", ".join("%s %s" % (k, "PASS" if v else "FAIL") for k, v in verdict["part_a"].items()))
    print("  PART B (Table 1 label-free rows, pooled AUROC x 100, question split, mean over 5 seeds)")
    print("    %-22s %-11s %-19s %-9s %9s %9s %6s %8s  %s" % ("model", "dataset", "method", "unit", "published",
                                                              "harness", "sd", "diff", "status"))
    for x in verdict["part_b"]:
        st = "reproduced" if x["reproduced"] else ("matches 100 - harness (direction flipped)" if x["matches_flipped"]
                                                   else "not reproduced (within one seed s.d. of 2.00)"
                                                   if x["near_miss"] else "not reproduced")
        print("    %-22s %-11s %-19s %-9s %9.2f %9.2f %6.2f %+8.2f  %s"
              % (x["model"], x["dataset"], x["method"], x["granularity"], x["published"], x["harness"],
                 x["harness_std"], x["difference"], st))
    for m in verdict["missing"]:
        print("    MISSING %s" % m)
    for m in verdict["stale"]:
        print("    STALE %s" % m)
    print("  W2-E1 VERDICT: %s  (Table 1 reproduced: %s; %d more match only with the direction flipped; "
          "%d more miss by less than one seed s.d.)"
          % (verdict["verdict"], verdict["table1_reproduced"], verdict["table1_matches_only_flipped"],
             verdict["table1_near_miss"]))
    verdict["complete"] = True
    dst = os.path.join(out_dir, "w2e1_verdict.json")
    with open(dst + ".tmp", "w") as f:
        json.dump(verdict, f, indent=2)
    os.replace(dst + ".tmp", dst)
    return verdict


# ---------------------------------------------------------------------------------------------
# self-test: a tiny random model writes its own "stored" files; the check must pass on them and fail on each
# kind of corruption
# ---------------------------------------------------------------------------------------------

class _TinyTokenizer:
    """Decodes ids the way 39 wrote decoded_text: special tokens (id 0) dropped, then strip()."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(" w%d" % i for i in ids if not (skip_special_tokens and i == 0))


def self_test():
    import tempfile
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=24,
                                         num_attention_heads=4, num_key_value_heads=4,
                                         max_position_embeddings=128)).float()
    model.eval()
    tok = _TinyTokenizer()
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    mf = "tiny"
    os.makedirs(os.path.join(tmp, mf))
    for ds in DATASETS:
        n_q, K = 20, 10
        pid = np.repeat(np.arange(n_q) * 3 + 1, K)
        ids, pls, y, peaks, texts = [], [], [], [], []
        for q in range(n_q):
            prompt = rng.integers(1, 64, size=6).tolist()
            dup = rng.integers(1, 64, size=4).tolist()
            for k in range(K):
                # beams 1-2 identical; an empty answer at beam 0 of question 0 (the case Gemini flagged) and at
                # beam 9 elsewhere
                if (q == 0 and k == 0) or k == 9:
                    ans = []
                elif k in (1, 2):
                    ans = dup
                else:
                    ans = rng.integers(1, 64, size=int(rng.integers(2, 7))).tolist()
                ids.append(torch.tensor(prompt + ans))
                pls.append(len(prompt))
                texts.append(tok.decode(ans, skip_special_tokens=True).strip())
                y.append(int(q % 4 == 0 or rng.uniform() < 0.4))
                got = replay_answer(model, prompt + ans, len(prompt), "cpu")
                peaks.append(np.zeros((9, 32), np.float32) if got is None else got)
        y = np.asarray(y)
        seq_d = {"input_ids": ids, "prompt_len": pls, "prompt_id": pid.tolist(), "all_hallucination_flag": y.tolist(),
                 "decoded_text": texts}
        torch.save(seq_d, os.path.join(tmp, mf, "%s_sequences_v1.pt" % ds))
        nlls = replay_nll_batched(model, seq_d, pid, np.unique(pid), "cpu")    # as 94 wrote them
        np.savez_compressed(os.path.join(tmp, mf, "%s_phase2_features.npz" % ds),
                            static_max=np.stack(peaks).astype(np.float16), label=y, prompt_id=pid)
        np.savez_compressed(os.path.join(tmp, mf, "%s_answer_nll.npz" % ds), nll=np.asarray(nlls),
                            n_tokens=np.asarray([len(i) - p for i, p in zip(ids, pls)]), prompt_id=pid, label=y,
                            model_id=np.array("tiny"))

    def go(name):
        return run(mf, tmp, os.path.join(tmp, name), "cpu", model=model, tokenizer=tok, model_id="tiny")

    def path(ds, f):
        return os.path.join(tmp, mf, "%s_%s" % (ds, f))

    rep = go("out")
    assert rep["pass"] and rep["complete"], json.dumps(rep, default=float)[:3000]
    c = rep["cells"]["truthfulqa"]
    assert c["files"]["duplicate_answers_within_question"] >= 20 and c["files"]["empty_answers"] == 21
    assert c["replay"]["coverage_complete"] and c["replay"]["features"]["rows_replayed"] == 200 - 21
    assert all(x["caught"] for x in c["replay"]["controls"].values()), c["replay"]["controls"]
    print("  [PASS] files written by the model itself pass on every row; identical answers and empty answers "
          "(including at beam 0) are handled; all four in-run controls are caught")

    def corrupt_and_expect_fail(fname, edit, what, ds="truthfulqa"):
        p = path(ds, fname)
        if fname.endswith(".pt"):
            orig = torch.load(p, weights_only=False)
            new = edit({k: (list(v) if isinstance(v, list) else v) for k, v in orig.items()})
            torch.save(new, p)
        else:
            orig = dict(np.load(p))
            new = edit({k: v.copy() for k, v in orig.items()})
            np.savez_compressed(p, **new)
        r = go("out_" + what.replace(" ", "_"))
        if fname.endswith(".pt"):
            torch.save(orig, p)
        else:
            np.savez_compressed(p, **orig)
        other = [d for d in DATASETS if d != ds][0]
        assert not r["cells"][ds]["pass"] and r["cells"][other]["pass"], what
        print("  [PASS] caught: %s" % what)
        return r

    man = build_manifest(torch.load(path("truthfulqa", "sequences_v1.pt"), weights_only=False))
    rows = np.flatnonzero(man["prompt_id"] == man["prompt_id"][30])
    a, b = rows[3], rows[4]

    def swap_feat(d):
        d["static_max"][[a, b]] = d["static_max"][[b, a]]
        return d
    corrupt_and_expect_fail("phase2_features.npz", swap_feat, "two siblings swapped in the features file")

    def swap_nll(d):
        d["nll"][[a, b]] = d["nll"][[b, a]]
        return d
    corrupt_and_expect_fail("answer_nll.npz", swap_nll, "two siblings swapped in the likelihood file")

    def shift_nll(d):
        d["nll"][a] += NLL_SHIFT
        return d
    corrupt_and_expect_fail("answer_nll.npz", shift_nll, "one likelihood shifted by 5e-4 nats")

    def swap_text(d):
        t = list(d["decoded_text"])
        t[a], t[b] = t[b], t[a]
        d["decoded_text"] = t
        return d
    r = corrupt_and_expect_fail("sequences_v1.pt", swap_text, "two siblings' texts swapped in the sequences file")
    assert r["cells"]["truthfulqa"]["replay"]["text"]["n_mismatch"] == 2

    def bad_prompt(d):
        ids = list(d["input_ids"])
        x = ids[a].clone()
        x[0] = (int(x[0]) % 63) + 1
        ids[a] = x
        d["input_ids"] = ids
        return d
    r = corrupt_and_expect_fail("sequences_v1.pt", bad_prompt, "one answer with a different prompt")
    assert r["cells"]["truthfulqa"]["replay"]["text"]["prompt_mismatch_questions"]

    def flip_label(d):
        d["label"][5] = 1 - d["label"][5]
        return d
    r = corrupt_and_expect_fail("answer_nll.npz", flip_label, "a label that disagrees between files", ds="tydiqa_gp")
    assert not r["cells"]["tydiqa_gp"]["files"]["labels_equal"]

    def nan_feat(d):
        d["static_max"][a, 0, 0] = np.nan
        return d
    corrupt_and_expect_fail("phase2_features.npz", nan_feat, "a non-finite feature value")

    assert answer_key([1, 2], [3]) != answer_key([1], [2, 3])
    print("  [PASS] keys are length-delimited: the prompt/answer boundary is part of the key")

    # the verdict: INCOMPLETE without method results, PASS with all, FAIL when a cell failed, INCOMPLETE when a
    # report is from another version or a method file describes the wrong cell
    out, meth = os.path.join(tmp, "sum"), os.path.join(tmp, "methods")
    os.makedirs(out)
    os.makedirs(meth)

    def write_reports(pass_llama_tqa=True, version=CHECK_VERSION):
        for mf2 in MODELS:
            cells = {ds: {"pass": not (mf2 == "llama-3.1-8b" and ds == "truthfulqa" and not pass_llama_tqa),
                          "replay": {"coverage_complete": True}, "files": {"rows": {"sequences": 100}}}
                     for ds in DATASETS}
            with open(os.path.join(out, "provenance_%s.json" % mf2), "w") as f:
                json.dump({"cells": cells, "complete": True, "check_version": version,
                           "script_sha256": SCRIPT_SHA256}, f)
    write_reports()
    assert summarize(out, meth)["verdict"] == "INCOMPLETE"
    for (mf2, ds), row in TABLE1.items():
        for me, pub in row.items():
            with open(os.path.join(meth, "%s_%s_%s.json" % (me, mf2, ds)), "w") as f:
                json.dump({"method": me, "model_folder": mf2, "dataset": ds, "n_beams": 100, "granularity": "beam",
                           "protocols": {"question": {"pooled_auroc_mean": (pub + (0.5 if me != "perplexity" else 9.0))
                                                      / 100, "pooled_auroc_std": 0.01}}}, f)
    v = summarize(out, meth)
    assert v["verdict"] == "PASS" and v["table1_reproduced"] == "12 of 16", v["table1_reproduced"]
    assert v["table1_matches_only_flipped"] == 0
    write_reports(pass_llama_tqa=False)
    assert summarize(out, meth)["verdict"] == "FAIL"
    write_reports(version=2)
    assert summarize(out, meth)["verdict"] == "INCOMPLETE"
    write_reports()
    p = os.path.join(meth, "eigenscore_llama-3.1-8b_tydiqa_gp.json")
    d = json.load(open(p))
    d["dataset"] = "truthfulqa"
    json.dump(d, open(p, "w"))
    assert summarize(out, meth)["verdict"] == "INCOMPLETE"
    print("  [PASS] the W2-E1 verdict is INCOMPLETE, PASS and FAIL in the right cases, and rejects reports from "
          "another check version and method files that describe another cell")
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
