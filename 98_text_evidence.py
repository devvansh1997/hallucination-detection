"""
98_text_evidence.py -- W2-E2's text evidence, computed once per cell and stored with the manifest keys.

Design: docs/wave2/W2-E2_design.md (version 3), section 4. Per answer row it writes:
  form       log word count, log token count, empty flag
  siblings   mean ROUGE-L F1 to the 9 siblings; fraction of siblings that agree (normalised exact
             match, or ROUGE-L >= 0.7)
  passage    (tydiqa_gp only) SQuAD2 reader span F1 / exact match to the answer (span match), span
             score and no-answer margin (reader confidence), token grounding share and substring flag,
             NLI max entailment and max contradiction over passage windows
  embeddings MiniLM vector of the answer, and of the question alone (per question)
The likelihood features come from 94's file and are read by 99, not here.

Row identity: every row carries its manifest key (97.build_manifest, the key W2-E1 certified) and text
key; 99 refuses an evidence file whose keys differ from its own manifest.

Usage:
  python 98_text_evidence.py --self-test
  python 98_text_evidence.py --fetch-models            # login node, once (downloads the two readers)
  python 98_text_evidence.py --model_folder qwen-2.5-7b-instruct --dataset tydiqa_gp
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import string
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

QA_READER = "deepset/roberta-base-squad2"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
QA_MAX_LEN, QA_STRIDE, QA_MAX_ANSWER_TOKENS, QA_TOP_K = 384, 128, 30, 20
NLI_MAX_LEN, NLI_STRIDE = 512, 128
AGREE_ROUGE = 0.7
TYDI_PREFIX = ("Concisely answer the following question based on the information in the given passage:"
               "\nPassage:\n")
PASSAGE_DATASETS = ("tydiqa_gp",)
VERSION = 1

FORM_NAMES = ["log_words", "log_tokens", "empty"]
SIBLING_NAMES = ["sib_rougeL_mean", "sib_agree_frac"]
SPAN_MATCH_NAMES = ["span_f1", "span_em"]
READER_NAMES = ["span_score", "noans_margin"]
GROUND_NAMES = ["ground_share", "ground_substring"]
NLI_NAMES = ["nli_entail_max", "nli_contra_max"]
PASSAGE_NAMES = SPAN_MATCH_NAMES + READER_NAMES + GROUND_NAMES + NLI_NAMES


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
                return h.hexdigest()
            h.update(b)


SCRIPT_SHA256 = sha256_file(os.path.abspath(__file__))


def evidence_names(dataset):
    return FORM_NAMES + SIBLING_NAMES + (PASSAGE_NAMES if dataset in PASSAGE_DATASETS else [])


# ---------------------------------------------------------------------------------------------
# text utilities (pure; covered by the self-test)
# ---------------------------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize(s):
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def tokens(s):
    return normalize(s).split()


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l_f1(a, b):
    """ROUGE-L F1 on normalised token lists. Two empty texts score 0 (no evidence of agreement)."""
    m = lcs_len(a, b)
    if m == 0:
        return 0.0
    p, r = m / len(a), m / len(b)
    return 2 * p * r / (p + r)


def token_f1(a, b):
    """SQuAD token F1 on normalised token lists (bag of tokens)."""
    if not a or not b:
        return float(a == b)
    common = {}
    for t in a:
        common[t] = common.get(t, 0) + 1
    hit = 0
    for t in b:
        if common.get(t, 0) > 0:
            hit += 1
            common[t] -= 1
    if hit == 0:
        return 0.0
    p, r = hit / len(a), hit / len(b)
    return 2 * p * r / (p + r)


def parse_prompt(prompt, dataset):
    """(question, passage or None) from the decoded prompt, by the dataset's fixed template."""
    s = prompt.strip()
    if not s.endswith("\nA:"):
        raise ValueError("prompt does not end with the answer cue: %r" % s[-40:])
    s = s[:-len("\nA:")]
    if dataset in PASSAGE_DATASETS:
        if not s.startswith(TYDI_PREFIX):
            raise ValueError("passage prompt does not start with the template: %r" % s[:60])
        body = s[len(TYDI_PREFIX):]
        cut = body.rfind("\nQ: ")
        if cut < 0:
            raise ValueError("no question marker in a passage prompt")
        return body[cut + len("\nQ: "):].strip(), body[:cut]
    if not s.startswith("Q: "):
        raise ValueError("closed-book prompt does not start with 'Q: ': %r" % s[:40])
    return s[len("Q: "):].strip(), None


def sibling_features(texts):
    """For the answers of one question: mean ROUGE-L F1 to the others, fraction of others that agree."""
    toks = [tokens(t) for t in texts]
    norm = [" ".join(t) for t in toks]
    n = len(texts)
    out = np.zeros((n, 2))
    if n < 2:
        return out
    r = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r[i, j] = r[j, i] = rouge_l_f1(toks[i], toks[j])
    for i in range(n):
        others = [j for j in range(n) if j != i]
        out[i, 0] = r[i, others].mean()
        agree = [(norm[i] != "" and norm[i] == norm[j]) or r[i, j] >= AGREE_ROUGE for j in others]
        out[i, 1] = float(np.mean(agree))
    return out


def grounding(answer, passage):
    a = tokens(answer)
    if not a:
        return 0.0, 0.0
    p_norm = normalize(passage)
    pset = set(p_norm.split())
    share = sum(t in pset for t in a) / len(a)
    sub = float((" " + " ".join(a) + " ") in (" " + p_norm + " "))
    return share, sub


def form_features(texts, n_tokens):
    words = np.array([len(t.split()) for t in texts], dtype=np.float64)
    return np.stack([np.log1p(words), np.log1p(np.asarray(n_tokens, dtype=np.float64)),
                     (np.array([t.strip() == "" for t in texts])).astype(np.float64)], axis=1)


def best_span(start, end, ctx_mask, offsets, max_len=QA_MAX_ANSWER_TOKENS, top_k=QA_TOP_K):
    """Best non-null span of one reader window: (score, char_start, char_end), or None. start/end are
    logits over the window's tokens; ctx_mask marks passage tokens; offsets map tokens to characters."""
    idx = np.where(ctx_mask)[0]
    if len(idx) == 0:
        return None
    s_top = idx[np.argsort(-start[idx], kind="stable")[:top_k]]
    e_top = idx[np.argsort(-end[idx], kind="stable")[:top_k]]
    best = None
    for s in s_top:
        for e in e_top:
            if e < s or e - s + 1 > max_len:
                continue
            sc = float(start[s] + end[e])
            if best is None or sc > best[0]:
                best = (sc, int(offsets[s][0]), int(offsets[e][1]))
    return best


def reader_result(windows):
    """Combine a question's reader windows. windows: list of (start, end, ctx_mask, offsets).
    Returns (span_char_start, span_char_end, span_score, noans_margin); the null score is the smallest
    window null score (start[0] + end[0]), as in the standard SQuAD2 post-processing."""
    best, null = None, None
    for start, end, ctx, off in windows:
        nl = float(start[0] + end[0])
        null = nl if null is None else min(null, nl)
        b = best_span(start, end, ctx, off)
        if b is not None and (best is None or b[0] > best[0]):
            best = b
    if best is None:
        return 0, 0, float("-inf"), float("-inf")
    return best[1], best[2], best[0], best[0] - null


# ---------------------------------------------------------------------------------------------
# models (GPU)
# ---------------------------------------------------------------------------------------------

def run_reader(questions, passages, device, batch=32):
    """One span per question: list of (span_text, span_score, noans_margin)."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QA_READER)
    model = AutoModelForQuestionAnswering.from_pretrained(QA_READER).to(device).eval()
    out = []
    with torch.no_grad():
        for q, p in zip(questions, passages):
            enc = tok(q, p, truncation="only_second", max_length=QA_MAX_LEN, stride=QA_STRIDE,
                      return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
                      return_tensors="np")
            windows = []
            for a in range(0, len(enc["input_ids"]), batch):
                ids = torch.as_tensor(enc["input_ids"][a:a + batch], device=device)
                am = torch.as_tensor(enc["attention_mask"][a:a + batch], device=device)
                r = model(input_ids=ids, attention_mask=am)
                st, en = r.start_logits.float().cpu().numpy(), r.end_logits.float().cpu().numpy()
                for k in range(len(ids)):
                    w = a + k
                    ctx = np.array([sid == 1 for sid in enc.sequence_ids(w)])
                    windows.append((st[k], en[k], ctx, enc["offset_mapping"][w]))
            cs, ce, sc, mg = reader_result(windows)
            out.append((p[cs:ce], sc, mg))
            if len(out) % 50 == 0:
                print("    reader: %d of %d questions" % (len(out), len(questions)), flush=True)
    return out


def run_nli(pairs, device, batch=16):
    """pairs: list of (passage, hypothesis). Returns (max entailment, max contradiction) over the
    passage's windows, which together cover the whole passage."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    if "entailment" not in lab or "contradiction" not in lab:
        raise SystemExit("NLI model labels are %r; expected entailment and contradiction" % lab)
    ie, ic = lab["entailment"], lab["contradiction"]
    out = np.zeros((len(pairs), 2))
    with torch.no_grad():
        for i, (prem, hyp) in enumerate(pairs):
            enc = tok(prem, hyp, truncation="only_first", max_length=NLI_MAX_LEN, stride=NLI_STRIDE,
                      return_overflowing_tokens=True, padding=True, return_tensors="pt")
            enc.pop("overflow_to_sample_mapping", None)
            probs = []
            for a in range(0, enc["input_ids"].shape[0], batch):
                part = {k: v[a:a + batch].to(device) for k, v in enc.items()}
                probs.append(torch.softmax(model(**part).logits.float(), dim=-1).cpu().numpy())
            pr = np.concatenate(probs)
            out[i] = pr[:, ie].max(), pr[:, ic].max()
            if (i + 1) % 250 == 0:
                print("    nli: %d of %d pairs" % (i + 1, len(pairs)), flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# the cell
# ---------------------------------------------------------------------------------------------

def out_path(data_dir, model_folder, dataset):
    return os.path.join(data_dir, model_folder, "%s_text_evidence.npz" % dataset)


def compute(seq, man, dataset, tokenizer, device, encode=None, reader=None, nli=None):
    """All evidence for one cell. encode/reader/nli are injectable for the self-test."""
    pid = man["prompt_id"]
    texts = [str(t) for t in seq["decoded_text"]]
    n = len(texts)
    qids = list(dict.fromkeys(pid.tolist()))
    rows_of = {q: np.where(pid == q)[0] for q in qids}

    question, passage = {}, {}
    for q in qids:
        i = int(rows_of[q][0])
        ids = np.asarray(seq["input_ids"][i].tolist() if hasattr(seq["input_ids"][i], "tolist")
                         else seq["input_ids"][i], dtype=np.int64)
        prompt = tokenizer.decode(ids[:int(seq["prompt_len"][i])].tolist(), skip_special_tokens=True)
        question[q], passage[q] = parse_prompt(prompt, dataset)

    names = evidence_names(dataset)
    ev = np.full((n, len(names)), np.nan)
    ev[:, 0:3] = form_features(texts, man["n_tokens"])
    for q in qids:
        r = rows_of[q]
        ev[r, 3:5] = sibling_features([texts[i] for i in r])

    span_text = np.array([""] * len(qids), dtype=object)
    if dataset in PASSAGE_DATASETS:
        res = reader([question[q] for q in qids], [passage[q] for q in qids], device)
        pairs, pair_rows, cache = [], [], {}
        for k, q in enumerate(qids):
            st, sc, mg = res[k]
            span_text[k] = st
            stoks = tokens(st)
            for i in rows_of[q]:
                at = tokens(texts[i])
                ev[i, 5] = token_f1(at, stoks)
                ev[i, 6] = float(at == stoks)
                ev[i, 7], ev[i, 8] = sc, mg
                ev[i, 9], ev[i, 10] = grounding(texts[i], passage[q])
                hyp = "Question: %s Answer: %s" % (question[q], texts[i].strip())
                key = (q, hyp)
                if key not in cache:          # identical answers of one question share one NLI pass
                    cache[key] = len(pairs)
                    pairs.append((passage[q], hyp))
                pair_rows.append((i, cache[key]))
        scores = nli(pairs, device)
        for i, k in pair_rows:
            ev[i, 11], ev[i, 12] = scores[k]

    a_emb = encode(texts)
    q_emb = encode([question[q] for q in qids])
    return {"evidence": ev, "evidence_names": np.array(names), "a_emb": a_emb.astype(np.float32),
            "q_emb": q_emb.astype(np.float32), "q_pid": np.array(qids, dtype=np.int64),
            "q_text": np.array([question[q] for q in qids]),
            "span_text": np.array([str(s) for s in span_text])}


def write(path, man, out, meta):
    tmp = path + ".tmp.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(tmp, key=man["key"], text_key=man["text_key"], prompt_id=man["prompt_id"],
             label=man["label"], meta=np.array(json.dumps(meta, sort_keys=True)), **out)
    os.replace(tmp, path)


def load_evidence(path, man):
    """The evidence file, refused unless its keys equal the manifest's row for row (W2-E2 gate 3)."""
    d = np.load(path, allow_pickle=False)
    for k in ("key", "text_key", "prompt_id", "label"):
        if not np.array_equal(d[k], man[k]):
            raise SystemExit("%s: column %s differs from the manifest; refusing to use it" % (path, k))
    return d


def run(model_folder, dataset, data_dir, device, force):
    import torch
    import yaml
    from transformers import AutoTokenizer
    s97, s92 = _load("s97", "97_provenance_check.py"), _load("s92", "92_text_and_forest.py")
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    if threads > 0:
        torch.set_num_threads(threads)
    path = out_path(data_dir, model_folder, dataset)
    if os.path.exists(path) and not force:
        raise SystemExit("%s exists; pass --force to rebuild it" % path)
    seq_path = os.path.join(data_dir, model_folder, "%s_sequences_v1.pt" % dataset)
    t0 = time.time()
    seq = torch.load(seq_path, weights_only=False)
    man = s97.build_manifest(seq)
    cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
    model_id = [m["id"] for m in cfg["models"] if m["folder"] == model_folder][0]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    etok, emodel = s92.load_encoder()

    def encode(texts):      # 92's encoder, on CPU as in Wave 1 (MiniLM is small; short texts)
        return s92.encode(texts, etok, emodel)

    out = compute(seq, man, dataset, tokenizer, device, encode=encode, reader=run_reader, nli=run_nli)
    meta = {"version": VERSION, "script_sha256": SCRIPT_SHA256, "sequences_sha256": sha256_file(seq_path),
            "model_folder": model_folder, "dataset": dataset, "qa_reader": QA_READER, "nli_model": NLI_MODEL,
            "encoder": s92.ENCODER, "elapsed_s": round(time.time() - t0, 1)}
    write(path, man, out, meta)
    ev = out["evidence"]
    print("wrote %s: %d rows, %d evidence columns, %d questions, %.0f s"
          % (path, len(ev), ev.shape[1], len(out["q_pid"]), time.time() - t0), flush=True)
    for j, nm in enumerate(out["evidence_names"]):
        col = ev[:, j]
        print("  %-18s mean %8.4f  nan %d" % (nm, np.nanmean(col), int(np.isnan(col).sum())), flush=True)


def survey(data_dir, out_path_json, models=("qwen-2.5-7b-instruct", "llama-3.1-8b"),
           datasets=("truthfulqa", "nq_open", "tydiqa_gp")):
    """Design section 11 step 1: mixed-question counts (the NQ-Open gate-cell rule, section 2) and which
    stored all-layer summaries exist (H_sel coverage). Labels only; nothing is fitted."""
    import torch
    alllayers = os.path.join(os.path.dirname(os.path.normpath(data_dir)), "data-alllayers")
    rep = {"data_dir": data_dir, "alllayers_dir": alllayers, "gate_cell_min_mixed": 240, "cells": {}}
    for mo in models:
        files = sorted(os.listdir(os.path.join(alllayers, mo))) if os.path.isdir(os.path.join(alllayers, mo)) else []
        for ds in datasets:
            sp = os.path.join(data_dir, mo, "%s_sequences_v1.pt" % ds)
            c = {"sequences": os.path.exists(sp)}
            if c["sequences"]:
                seq = torch.load(sp, weights_only=False)
                pid = np.asarray(seq["prompt_id"], dtype=np.int64)
                y = np.asarray([int(v) for v in seq["all_hallucination_flag"]])
                _, inv = np.unique(pid, return_inverse=True)
                nw, nn = np.bincount(inv, weights=y), np.bincount(inv)
                mixed = (nw > 0) & (nw < nn)
                c.update({"questions": int(len(nn)), "mixed": int(mixed.sum()), "all_wrong": int((nw == nn).sum()),
                          "all_right": int((nw == 0).sum()), "pairs": int((nw * (nn - nw))[mixed].sum()),
                          "gate_cell": bool(mixed.sum() >= 240)})
            for k in ("answer_nll.npz", "phase2_features.npz", "text_evidence.npz"):
                c[k] = os.path.exists(os.path.join(data_dir, mo, "%s_%s" % (ds, k)))
            c["alllayers_files"] = [f for f in files if f.startswith(ds)]
            rep["cells"]["%s/%s" % (mo, ds)] = c
            print("%-22s %-10s %s" % (mo, ds, json.dumps({k: v for k, v in c.items() if k != "alllayers_files"})),
                  flush=True)
            print("    all-layer files: %s" % (c["alllayers_files"] or "none"), flush=True)
    os.makedirs(os.path.dirname(out_path_json), exist_ok=True)
    json.dump(rep, open(out_path_json, "w"), indent=1)
    print("wrote", out_path_json, flush=True)


def fetch_models():
    from transformers import (AutoModelForQuestionAnswering, AutoModelForSequenceClassification,
                              AutoTokenizer)
    for name, cls in ((QA_READER, AutoModelForQuestionAnswering), (NLI_MODEL, AutoModelForSequenceClassification)):
        AutoTokenizer.from_pretrained(name)
        cls.from_pretrained(name)
        print("cached", name, flush=True)
    _load("s92", "92_text_and_forest.py").load_encoder()
    print("cached encoder", flush=True)


# ---------------------------------------------------------------------------------------------
# self-test (CPU, no downloads)
# ---------------------------------------------------------------------------------------------

def self_test():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)
        ok = ok and bool(cond)

    check(normalize("The  Eiffel-Tower!") == "eiffeltower", "normalize drops articles and punctuation")
    check(abs(rouge_l_f1("a b c d".split(), "a c d".split()) - 2 * (3 / 4) * 1 / (3 / 4 + 1)) < 1e-12,
          "ROUGE-L F1 on a known pair")
    check(rouge_l_f1([], []) == 0.0, "two empty answers do not count as agreeing")
    check(token_f1(["paris"], ["paris"]) == 1.0 and token_f1(["paris"], ["rome"]) == 0.0, "token F1")
    q, p = parse_prompt("Q: who wrote hamlet?\nA:", "truthfulqa")
    check(q == "who wrote hamlet?" and p is None, "closed-book prompt parsed")
    q, p = parse_prompt(TYDI_PREFIX + "Hamlet is a play.\nQ: not this\nmore passage\nQ: who wrote it?\nA:",
                        "tydiqa_gp")
    check(q == "who wrote it?" and p == "Hamlet is a play.\nQ: not this\nmore passage",
          "passage prompt parsed at the LAST question marker")
    try:
        parse_prompt("Answer this: who?\nA:", "nq_open")
        check(False, "a prompt off the template is refused")
    except ValueError:
        check(True, "a prompt off the template is refused")

    sf = sibling_features(["Paris", "paris.", "Rome", ""])
    check(sf[0, 1] == 1 / 3 and sf[2, 1] == 0.0 and sf[3, 1] == 0.0, "sibling agree fraction (EM, empty)")
    check(abs(sf[0, 0] - 1 / 3) < 1e-12, "sibling mean ROUGE-L")
    check(grounding("the Globe theatre", "Built as the Globe Theatre in 1599") == (1.0, 1.0), "grounding")
    check(grounding("Globe 1600", "Built as the Globe Theatre in 1599") == (0.5, 0.0), "partial grounding")

    st = np.array([5.0, 0.1, 3.0, 0.2, 0.0]); en = np.array([5.0, 0.0, 0.1, 4.0, 0.0])
    ctx = np.array([False, True, True, True, True]); off = [(0, 0), (0, 4), (5, 9), (10, 14), (15, 19)]
    b = best_span(st, en, ctx, off)
    check(b == (7.0, 5, 14), "best span skips the CLS token and respects start <= end")
    cs, ce, sc, mg = reader_result([(st, en, ctx, off), (st - 10, en - 10, ctx, off)])
    check((cs, ce, sc) == (5, 14, 7.0) and abs(mg - (7.0 - (-10.0))) < 1e-12,
          "null score is the minimum over windows; margin = best span - null")

    # an end-to-end cell with stub models
    class Tok:
        def decode(self, ids, skip_special_tokens=True):
            return {1: TYDI_PREFIX + "The Globe was built in 1599.\nQ: when was the globe built?\nA:"}[ids[0]]
    texts = ["1599", "1599.", "in 1600", "", "1599", "the year 1599", "1601", "1599", "1599", "never"]
    seq = {"decoded_text": texts, "input_ids": [[1, 9, 9]] * 10, "prompt_len": [1] * 10}
    man = {"prompt_id": np.zeros(10, dtype=np.int64), "n_tokens": np.full(10, 2),
           "key": np.array(["k%d" % i for i in range(10)]), "text_key": np.array(["t%d" % i for i in range(10)]),
           "label": np.array([0, 0, 1, 1, 0, 0, 1, 0, 0, 1])}
    calls = []

    def nli(pairs, device):
        calls.append(len(pairs))
        return np.array([[0.9 if "1599" in h else 0.1, 0.1 if "1599" in h else 0.8] for _, h in pairs])
    out = compute(seq, man, "tydiqa_gp", Tok(), "cpu",
                  encode=lambda t: np.ones((len(t), 4)),
                  reader=lambda qs, ps, d: [("1599", 9.0, 4.0)], nli=nli)
    ev, nm = out["evidence"], list(out["evidence_names"])
    check(not np.isnan(ev).any() and ev.shape == (10, len(evidence_names("tydiqa_gp"))), "no missing evidence")
    check(ev[0, nm.index("span_em")] == 1 and ev[2, nm.index("span_em")] == 0, "span match per answer")
    check(ev[0, nm.index("nli_entail_max")] == 0.9 and ev[6, nm.index("nli_contra_max")] == 0.8, "NLI per answer")
    check(calls == [7], "identical answers share one NLI pass (10 rows, 7 distinct hypotheses)")
    check(ev[3, nm.index("empty")] == 1 and ev[3, nm.index("ground_share")] == 0, "empty answer handled")

    import tempfile
    d = tempfile.mkdtemp()
    pth = os.path.join(d, "m", "ds_text_evidence.npz")
    write(pth, man, out, {"version": VERSION})
    load_evidence(pth, man)
    check(True, "evidence file round-trips against its manifest")
    bad = dict(man)
    bad["key"] = man["key"].copy()
    bad["key"][4] = "tampered"
    try:
        load_evidence(pth, bad)
        check(False, "a key mismatch is refused")
    except SystemExit:
        check(True, "a key mismatch is refused")
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--fetch-models", action="store_true")
    p.add_argument("--survey", action="store_true", help="mixed counts and all-layer coverage, then exit")
    p.add_argument("--model_folder")
    p.add_argument("--dataset", choices=["truthfulqa", "nq_open", "tydiqa_gp"])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.fetch_models:
        fetch_models()
        return
    if a.survey:
        import yaml
        dd = a.data_dir or yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
        if not os.path.isabs(dd):
            dd = os.path.join(HERE, dd)
        survey(dd, os.path.join(HERE, "results", "incremental_value", "survey.json"))
        return
    if not (a.model_folder and a.dataset):
        p.error("--model_folder and --dataset are required")
    data_dir = a.data_dir
    if data_dir is None:
        import yaml
        data_dir = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))["output"]["data_dir"]
    run(a.model_folder, a.dataset, data_dir, a.device, a.force)


if __name__ == "__main__":
    main()
