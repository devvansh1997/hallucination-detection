"""Score fixed answers with three readers and extract only missing matched windows.

One GPU job handles one reader and one dataset. The Qwen job also prepares
missing text evidence. The small receipt is published last for each writer.
See docs/wave3/reader_grid.md for the full design and resource plan.
"""
import argparse
import gc
import importlib
import json
from pathlib import Path
import time
import unicodedata

import numpy as np

matched = importlib.import_module("105_matched_reader_value")
m, sc, s99 = matched.m, matched.sc, matched.s99
require = sc.require
Q, L, I, F = m.Q, m.L, m.I, matched.s100.FALCON
WRITERS = (L, F, Q)
READERS = (Q, L, I)
T, Y, N, V = "truthfulqa", "tydiqa_gp", "nq_open", "triviaqa"
SIZES = {T: 817, Y: 440, N: 3610, V: 9960}
NEW = {T: (F,), Y: WRITERS, N: WRITERS, V: WRITERS}
IDS = {x["folder"]: x["id"] for x in sc.CONFIG["models"] if x["folder"] in (Q, L, I, F)}
OUT = sc.ROOT / "results/reader_grid"
FEATURES = matched.prev.CROSS / "reader_grid"
LOCK = sc.ROOT / "docs/wave3/reader_grid_inputs.sha256"
EXPECTED = {f: h for h, f in (x.split() for x in LOCK.read_text().splitlines())}
FIELDS = ("input_ids", "prompt_len", "decoded_text", "all_hallucination_flag")
ORDER = ("key", "prompt_id", "beam", "label")
# The first submission at f1a9dbc completed every reader except LLaMA-Base on TriviaQA.
INITIAL_SHA = "deb2997e510585f936930198035bfa8a5040c8d369bc04b4d62bcfdebd92d8ba"


def signature():
    files = (Path(__file__), LOCK, sc.ROOT / "92_text_and_forest.py")
    return {**matched.signature(), **{p.name: sc.SHA(p) for p in files}}


def initial_signature():
    return {**signature(), Path(__file__).name: INITIAL_SHA}


def sample(ds):
    if ds == V:
        return np.sort(np.random.default_rng(20261221).choice(SIZES[ds], 2000, replace=False))
    return np.arange(SIZES[ds])


def sequences(data, ds, w):
    import torch
    rel = w + "/" + ds + "_sequences_v1.pt"
    require(sc.SHA(data / rel) == EXPECTED[rel], "sequence digest mismatch " + rel)
    raw = torch.load(data / rel, map_location="cpu", weights_only=False)
    pid = np.asarray(raw["prompt_id"], dtype=np.int64)
    qs, counts = np.unique(pid, return_counts=True)
    require(np.array_equal(qs, np.arange(SIZES[ds])) and np.all(counts == sc.BEAMS), "question coverage " + rel)
    selected = sample(ds)
    ix = np.flatnonzero(np.isin(pid, selected))
    seq = {k: [raw[k][j] for j in ix] for k in FIELDS}
    seq["prompt_id"] = np.searchsorted(selected, pid[ix])
    return seq, ix


def manifest(seq):
    man = sc.s97.build_manifest(seq)
    man["blank"] = np.array([not t.strip() for t in seq["decoded_text"]])
    require((man["n_tokens"] > 0).all() and np.isin(man["label"], (0, 1)).all(), "invalid labels or tokens")
    return man


def tokenizers(directory=None):
    from transformers import AutoTokenizer
    t = {w: AutoTokenizer.from_pretrained(str(directory / w) if directory else IDS[w], local_files_only=True)
         for w in IDS}
    require(t[L].get_vocab() == t[I].get_vocab(), "LLaMA vocabularies differ")
    return t


def layout(ds, w, r):
    """Return (source for existing features, extraction). All new windows are matched."""
    # Layer 24 did not reproduce for the saved TriviaQA self-read. Never splice in those states.
    if r == I or (ds, w, r) == (V, L, L):
        return "none", "full"
    if w == r:
        if r == L and ds == Y:
            return "all", "reuse"
        return "own", "reuse" if r == Q else "tail"
    if ds in (T, Y) or (ds == N and w != F):
        return "cross", "reuse" if r == Q else "tail"
    return "none", "full"


def tag(w, r):
    return w + "__" + r


def small(ds, w, r):
    return OUT / ds / (tag(w, r) + ".npz")


def large(ds, w, r):
    return FEATURES / ds / (tag(w, r) + ".npz")


def evidence_path(data, ds, w):
    if w == F or ds == V:
        return FEATURES / ds / (w + "_evidence.npz")
    return data / w / (ds + "_text_evidence.npz")


def old_path(data, ds, w, r):
    origin, _ = layout(ds, w, r)
    if origin == "own":
        return data / w / (ds + "_phase2_features.npz")
    if origin == "all":
        return data.parent / "data-alllayers" / w / (ds + "_alllayers.npz")
    if origin == "cross":
        return matched.prev.CROSS / (r + "_reads_" + w) / (ds + "_window.npz")
    return None


def old_rows(z, origin, man, ix, ds):
    """Map the original beam order to the selected set before checking labels."""
    if origin == "all":
        order = np.argsort(z["beam_row"])
        require(np.array_equal(z["beam_row"][order], np.arange(len(order))), "all-layer permutation")
        order = order[ix]
    else:
        order = ix
    if origin == "cross":
        require(np.array_equal(z["generator_row"][order], ix), "cross-read order")
    require(np.array_equal(z["label"][order], man["label"]) and
            np.array_equal(z["prompt_id"][order], sample(ds)[man["prompt_id"]]), "old feature order")
    return order


def prepare(w, r, seq, man, prompts, toks):
    """Use original prompt ids and transfer the exact completion text, as in 65 and 104."""
    native = L if r == I else r
    src, dst = toks[w], toks[native]
    require(not sc.s65.check_same_questions(prompts, sc.s65.prompt_ids_by_question(seq), dst, src),
            "writer and reader prompts differ")
    if r == I:
        require(all(dst.decode(p) == toks[I].decode(p) for p in prompts.values()), "Instruct prompt mismatch")
    groups, counts = {}, []
    for j, q in enumerate(man["prompt_id"]):
        a = sc.s97.ids_of(seq["input_ids"][j])[int(seq["prompt_len"][j]):].tolist()
        text = src.decode(a, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        ids = a if native == w else sc.s65.reader_answer_ids(a, src, dst)[0]
        decoded = dst.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        require(ids and text.strip() == seq["decoded_text"][j] and
                unicodedata.normalize("NFC", decoded) == unicodedata.normalize("NFC", text),
                "missing or changed completion at %s row %d" % (w, j))
        eos = a[-1] == src.eos_token_id
        require((ids[-1] == dst.eos_token_id) == eos, "stop mismatch")
        if r == I:
            require(dst.decode(ids) == toks[I].decode(ids), "Instruct answer mismatch")
        counts.append((len(ids), len(text.encode("utf-8")), eos))
        groups.setdefault(int(q), []).append((j, ids))
    rows = {k: man[k] for k in ORDER}
    rows.update(zip(("ntok", "bytes", "eos"), np.array(counts, dtype=np.int64).T))
    return groups, rows


def evidence(data, ds, w, seq, man, tok):
    path = evidence_path(data, ds, w)
    s98 = s99.mods()["s98"]
    if not path.exists():
        require(ds == V or w == F, "missing previously verified text features")
        s92 = s99.mods()["s92"]
        etok, emodel = s92.load_encoder()
        result = s98.compute(seq, man, ds, tok, "cuda", encode=lambda texts: s92.encode(texts, etok, emodel),
                             reader=s98.run_reader, nli=s98.run_nli)
        meta = {"dataset": ds, "model_folder": w, "code": signature()}
        s98.write(str(path), man, result, meta)
    with s98.load_evidence(path, man) as z:
        require(list(z["evidence_names"]) == s98.evidence_names(ds), "wrong evidence features")
        if ds == V or w == F:
            require(json.loads(z["meta"].item())["code"] in (signature(), initial_signature()),
                    "stale grid evidence")
    return sc.SHA(path)


def allocate(n, d, mode):
    if mode == "reuse":
        return {}
    width = m.s64.WIDTH if mode == "full" else m.MATCH - m.OLD
    return {k: np.empty((n, width - int(mode == "full" and k.startswith("v")), d), dtype=np.float16)
            for k in m.FIELDS}


def batch(model, prompt, items, pad, device, start, mode, store, peak):
    """Capture probability summaries and only missing layers. Layer 24 verifies all reused windows."""
    import torch
    if mode == "tail":
        return m.read_batch(model, prompt, items, pad, device, "base", store, peak)

    def capture(*args, **kwargs):
        out = model(*args, output_hidden_states=True, **kwargs)
        a = len(prompt)
        for j, (row, ids) in enumerate(items):
            b = a + len(ids)
            if mode == "reuse":
                peak[row] = out.hidden_states[m.LAST][j, a:b].amax(dim=0).float().cpu().numpy()
            else:
                h = torch.stack([x[j, a:b] for x in out.hidden_states[start:start + m.s64.WIDTH]])
                pooled = sc.s65.s57.pool_answer(h.float().cpu().numpy(), ("core", "static", "velocity"))
                for k in m.FIELDS:
                    store[k][row] = pooled[k]
        return out

    return sc.batch(capture, prompt, [ids for _, ids in items], pad, device)


def agreement(ref, peak):
    require(ref.shape == peak.shape and len(peak) > 0, "missing layer 24 rows")
    corrs = []
    for first in range(0, len(peak), 256):
        sl = slice(first, first + 256)
        a, b = ref[sl].astype(np.float32), peak[sl].astype(np.float32)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        corrs.extend((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    return {"min_r": float(np.min(corrs)), "mean_r": float(np.mean(corrs))}


def replay(old, ds, origin, ix, man, peak):
    with np.load(old) as z:
        sel = old_rows(z, origin, man, ix, ds)
        field, layer = ("core", m.LAST) if origin == "all" else ("static_max", -1)
        ref = z[field][sel, layer]
    return {**agreement(ref, peak), "source_sha": sc.SHA(old)}


def repeat_fresh(model, prompts, groups, pad, device, store):
    """Check the new layer 24 from a second forward pass, using direct max pooling."""
    ref = store["core"][:, m.LAST - m.MATCH]
    peak = np.full_like(ref, np.nan)
    for q, items in groups.items():
        batch(model, prompts[q], items, pad, device, m.MATCH, "reuse", {}, peak)
    return agreement(ref, peak)


def header(ds, w, r):
    meta = {"dataset": ds, "writer": w, "reader": r, "reader_id": IDS[r], "code": signature(),
            "layout": list(layout(ds, w, r)), "start": m.OLD if r == Q else m.MATCH}
    if (ds, w, r) == (V, L, L):
        meta["replay"] = "fresh repeat"
    return meta


def validate(meta, rows, man, before_save=False):
    for k in ORDER:
        require(np.array_equal(rows[k], man[k]), "different " + k)
    for k in ("ntok", "bytes", "eos", "nll", "entropy"):
        x = rows[k]
        require(x.shape == man["key"].shape and np.isfinite(x).all() and np.all(x >= 0), "bad " + k)
    require(np.all(rows["ntok"] > 0) and np.all((rows["bytes"] > 0) | man["blank"]), "bad lengths")
    if meta["layout"][0] != "none" or meta.get("replay") == "fresh repeat":
        require(meta["min_r"] > 0.98 and meta["mean_r"] > 0.999, "layer replay failed: %s" % meta)
    if "self_nll_r" in meta:
        require(meta["self_nll_r"] > 0.999 and meta["self_nll_mae"] < 0.01, "native NLL check failed")
    if meta["layout"][1] != "reuse" and not before_save:
        require(len(meta["new_sha"]) == 64, "missing features")
    if meta["reader"] == Q:
        require(len(meta["evidence_sha"]) == 64, "missing evidence")


def verified(ds, w, man):
    scores, meta, digests = {}, {}, {}
    for r in READERS:
        path = small(ds, w, r)
        with np.load(path) as z:
            report = json.loads(z["meta"].item())
            expected = header(ds, w, r)
            if (ds, r) != (V, L) and report["code"] == initial_signature():
                expected["code"] = report["code"]
            require(all(report[k] == v for k, v in expected.items()), "incompatible " + str(path))
            scores[r] = {k: z[k] for k in z.files if k != "meta"}
        validate(report, scores[r], man)
        meta[r], digests[r] = report, sc.SHA(path)
    for key in ("bytes", "eos"):
        require(all(np.array_equal(scores[r][key], scores[Q][key]) for r in (L, I)), "different " + key)
    require(np.array_equal(scores[L]["ntok"], scores[I]["ntok"]), "LLaMA token counts differ")
    return scores, meta, digests


def extract(ds, w, r, model, data, prompts, toks, ev_hash):
    start = time.monotonic()
    seq, ix = sequences(data, ds, w)
    man = manifest(seq)
    groups, rows = prepare(w, r, seq, man, prompts, toks)
    del seq
    meta = header(ds, w, r)
    origin, mode = meta["layout"]
    count, width = len(ix), model.config.hidden_size
    store = allocate(count, width, mode)
    peak = np.empty((count, width), dtype=np.float16) if origin != "none" else None
    values = np.full((count, 2), np.nan)
    pad = toks[L if r == I else r].eos_token_id
    print(ds, w, r, "layout", origin, mode, "answers", count, flush=True)
    for j, (q, items) in enumerate(groups.items(), 1):
        vals = batch(model, prompts[q], items, pad, "cuda", meta["start"], mode, store, peak)
        values[[row for row, _ in items]] = vals
        if j % 250 == 0:
            print(w, j, "/", len(groups), "questions, %.0fs" % (time.monotonic() - start), flush=True)
    rows["nll"], rows["entropy"] = values.T
    if origin != "none":
        meta.update(replay(old_path(data, ds, w, r), ds, origin, ix, man, peak))
        print("layer 24 replay", meta["min_r"], meta["mean_r"], flush=True)
    if meta.get("replay") == "fresh repeat":
        meta.update(repeat_fresh(model, prompts, groups, pad, "cuda", store))
        print("fresh layer 24 repeat", meta["min_r"], meta["mean_r"], flush=True)
    if w == r and ds in (N, Y):
        with np.load(data / w / (ds + "_answer_nll.npz")) as z:
            require(np.array_equal(z["n_tokens"], rows["ntok"]), "native length mismatch")
            meta["self_nll_r"] = float(np.corrcoef(z["nll"], rows["nll"])[0, 1])
            meta["self_nll_mae"] = float(np.abs(z["nll"] - rows["nll"]).mean())
    if r == Q:
        meta["evidence_sha"] = ev_hash
    meta["revision"] = getattr(model.config, "_commit_hash", None)
    if store:
        require(all(np.isfinite(x).all() for x in store.values()), "invalid pooled values")
        validate(meta, rows, man, before_save=True)
        path = large(ds, w, r)
        sc.save_new(path, **store, **{k: man[k] for k in ORDER})
        meta.update(new_sha=sc.SHA(path), bytes=path.stat().st_size)
    validate(meta, rows, man)
    meta["elapsed"] = round(time.monotonic() - start, 1)
    sc.save_new(small(ds, w, r), meta=json.dumps(meta, allow_nan=False), **rows)
    print(ds, w, r, "ready", meta["elapsed"], "s", flush=True)


def run(ds, r, data):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    native = L if r == I else r
    prompts = sc.s65.prompt_ids_by_question(sequences(data, ds, native)[0])
    toks = tokenizers()
    ev_hashes, todo = {}, []
    for w in NEW[ds]:
        if small(ds, w, r).exists():
            print("receipt exists, skipping", w, flush=True)
            continue
        require(not large(ds, w, r).exists(), "features without receipt: " + tag(w, r))
        todo.append(w)
        if r == Q:
            seq = sequences(data, ds, w)[0]
            ev_hashes[w] = evidence(data, ds, w, seq, manifest(seq), toks[w])
            del seq
            gc.collect()
            torch.cuda.empty_cache()
    if not todo:
        return
    model = AutoModelForCausalLM.from_pretrained(IDS[r], local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
    require(model.config.num_hidden_layers == m.s64.N_BLOCKS[native], "reader layer count changed")
    for w in todo:
        extract(ds, w, r, model, data, prompts, toks, ev_hashes.get(w))
        gc.collect()


def verify_dataset(ds, data):
    all_hashes = []
    revisions = {r: set() for r in READERS}
    for w in NEW[ds]:
        man = manifest(sequences(data, ds, w)[0])
        _, meta, hashes = verified(ds, w, man)
        for r in READERS:
            revisions[r].add(meta[r]["revision"])
            all_hashes.append(hashes[r])
        print(ds, w, len(man["key"]), "answers,", int(man["blank"].sum()), "blank, replay",
              [(r, round(v["min_r"], 5)) for r, v in meta.items() if "min_r" in v], flush=True)
    require(all(len(v) == 1 for v in revisions.values()), "mixed model revisions")
    return all_hashes


def check_inputs(ds, data, toks):
    prompts = {r: sc.s65.prompt_ids_by_question(sequences(data, ds, r)[0]) for r in (Q, L)}
    for w in NEW[ds]:
        seq, ix = sequences(data, ds, w)
        man = manifest(seq)
        for r in READERS:
            groups, rows = prepare(w, r, seq, man, prompts[L if r == I else r], toks)
            require(len(groups) == len(sample(ds)) and len(rows["ntok"]) == len(ix), "incomplete rows")
        for p in sc.s65.prompt_ids_by_question(seq).values():
            s99.mods()["s98"].parse_prompt(toks[w].decode(p, skip_special_tokens=True), ds)
        print(ds, w, len(ix), "PASS", flush=True)


def self_test():
    import torch
    from types import SimpleNamespace

    class Toy:
        def __call__(self, ids, **kwargs):
            h = torch.stack([ids, ids * 2], dim=-1).float()
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 8).float(),
                                   hidden_states=[i * h for i in range(33)])
    assert len(np.unique(sample(V))) == 2000 and np.array_equal(sample(V), sample(V))
    assert sum(len(sample(ds)) * 10 * len(WRITERS) for ds in NEW) == 206010
    assert layout(Y, L, L) == ("all", "reuse") and layout(N, L, L) == ("own", "tail")
    assert layout(V, L, L) == ("none", "full") and old_path(sc.DATA, V, L, L) is None
    assert layout(V, F, Q) == ("none", "full") and layout(T, F, Q) == ("cross", "reuse")
    result = []
    for mode in ("reuse", "tail", "full"):
        store = allocate(2, 2, mode)
        peak = np.zeros((2, 2))
        result.append(batch(Toy(), [7], [(1, [2, 3]), (0, [4])], 0, "cpu", 19, mode, store, peak))
        if mode == "full":
            assert store["core"][1, 0, 0] == 57 and store["v05"][0, -1, 0] == 4
            copy = store["core"].copy()
            stats = repeat_fresh(Toy(), {0: [7]}, {0: [(1, [2, 3]), (0, [4])]}, 0, "cpu", store)
            assert stats["min_r"] > 0.999 and np.array_equal(store["core"], copy)
        else:
            assert np.array_equal(peak[:, 0], [96, 72])
    np.testing.assert_array_equal(result[0], result[1])
    np.testing.assert_array_equal(result[0], result[2])
    meta = {**header(V, L, L), **stats}
    rows = {k: np.ones(2) for k in (*ORDER, "ntok", "bytes", "eos", "nll", "entropy")}
    rows["blank"] = np.zeros(2, dtype=bool)
    validate(meta, rows, rows, before_save=True)
    try:
        validate(dict(meta, min_r=0.97606), rows, rows, before_save=True)
    except ValueError as exc:
        assert "layer replay failed" in str(exc)
    else:
        raise AssertionError("failed layer check accepted")
    print("PASS: grid, fixed sample, original layer check, tail and full windows, identical scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--reader", choices=READERS)
    op.add_argument("--check-inputs", action="store_true")
    op.add_argument("--verify", action="store_true")
    p.add_argument("--dataset", choices=SIZES)
    p.add_argument("--data-dir", type=Path, default=sc.DATA)
    p.add_argument("--tokenizer-dir", type=Path)
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.check_inputs:
        toks = tokenizers(args.tokenizer_dir)
        for ds in ([args.dataset] if args.dataset else NEW):
            check_inputs(ds, args.data_dir, toks)
    elif not args.dataset:
        p.error("choose --dataset")
    elif args.verify:
        print("Verified:", *verify_dataset(args.dataset, args.data_dir))
    else:
        run(args.dataset, args.reader, args.data_dir)
