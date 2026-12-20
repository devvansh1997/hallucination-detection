"""TruthfulQA matched readers. Extract the missing LLaMA windows and Instruct probabilities.

Reuse the original answer ids, 65's cross-read tokenization, 57's pooled features
and 101's causal scorer. No generation. See docs/wave3/matched_readers.md.
"""
import argparse
import importlib
import json
from pathlib import Path
import time

import numpy as np

s102 = importlib.import_module("102_probability_access")
sc = s102.sc
s64 = importlib.import_module("64_window_sweep")
require = sc.require
Q, L = sc.MODELS
I = L + "-instruct"
IDS = {m["folder"]: m["id"] for m in sc.CONFIG["models"] if m["folder"] in (Q, L, I)}
OLD = s64.REPORTED_START
MATCH = s64.depth_matched_start(s64.N_BLOCKS[Q], s64.N_BLOCKS[L])
LAST = OLD + s64.WIDTH - 1
END = MATCH + s64.WIDTH
LAYERS = {"base": (LAST, END), "instruct": (OLD, END)}
CELLS = (("base", Q), ("instruct", Q), ("instruct", L))
FIELDS = ("core", "q95", "q05", "v95", "v05")
OUT = sc.ROOT / "results/matched_readers"
FEATURES = s102.CROSS / "matched_truthfulqa"


def signature():
    files = [Path(__file__), Path(s64.__file__), Path(sc.s65.s57.__file__)]
    return {**s102.signature(), **{p.name: sc.SHA(p) for p in files}}


def tag(role, w):
    return role + "_" + w


def inputs(data, prov, prior):
    seqs, manifests, digests = sc.load_inputs(data, prov)
    scores, hashes = sc.verified(prior, manifests, digests)
    return seqs, manifests, scores, hashes


def prepare(w, seqs, toks, man, scores):
    """Both LLaMAs see the Base token stream, even where Instruct's default EOS differs."""
    prompts, groups, rows = sc.prepare(w, L, seqs, toks, man)
    expected = scores["writer" if w == L else "peer"]
    for k in rows:
        require(np.array_equal(rows[k], expected[k]), "token stream changed: " + k)
    a, b = toks[L], toks[I]
    require(a.get_vocab() == b.get_vocab(), "LLaMA vocabulary differs")
    for p in prompts.values():
        require(a.decode(p) == b.decode(p), "Instruct prompt mismatch")
    for group in groups.values():
        for i, ids in group:
            require(a.decode(ids) == b.decode(ids), "Instruct answer mismatch at row %d" % i)
    return prompts, groups, rows


def allocate(n, width, role):
    lo, hi = LAYERS[role]
    def size(k):
        return hi - lo - int(k.startswith("v") or role == "base")
    return {k: np.full((n, size(k), width), np.nan, dtype=np.float16) for k in FIELDS}


def read_batch(model, prompt, items, pad, device, role, store, overlap=None):
    """Use one forward pass for the probabilities and answer states. Drop the shared boundary once."""
    import torch
    lo, hi = LAYERS[role]

    def capture(*args, **kwargs):
        out = model(*args, **kwargs, output_hidden_states=True)
        start = len(prompt)
        for j, (row, answer) in enumerate(items):
            hidden = torch.stack([out.hidden_states[t][j, start:start + len(answer)] for t in range(lo, hi)])
            pooled = sc.s65.s57.pool_answer(hidden.float().cpu().numpy(), ("core", "static", "velocity"))
            if role == "base":
                overlap[row] = pooled["core"][0]
                # Existing static layers end at 24, updates at 23 -> 24.
                for k in ("core", "q95", "q05"):
                    pooled[k] = pooled[k][1:]
            for k in FIELDS:
                store[k][row] = pooled[k]
        return out

    return sc.batch(capture, prompt, [ids for _, ids in items], pad, device)


def validate_control(overlap, rows, ref, man):
    """Check every row on the common layer and replay the previous LLaMA-on-Qwen likelihoods."""
    path = s102.CROSS / ("%s_reads_%s" % (L, Q)) / (sc.DS + "_window.npz")
    with np.load(path) as z:
        require(np.array_equal(z["generator_row"], np.arange(len(overlap))) and
                np.array_equal(z["label"], man["label"]) and np.array_equal(z["prompt_id"], man["prompt_id"]),
                "old cross-read rows differ")
        pinned = z["static_max"][:, -1].astype(np.float32)
    a, b = overlap.astype(np.float32), pinned
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    corr = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    nll_r = float(np.corrcoef(ref["nll"], rows["nll"])[0, 1])
    err = float(np.abs(ref["nll"] - rows["nll"]).mean())
    check = {"min_corr": float(corr.min()), "mean_corr": float(corr.mean()), "nll_corr": nll_r,
             "nll_mae": err, "original_sha": sc.SHA(path)}
    check_control(check)
    return check


def check_control(c):
    require(c["min_corr"] > 0.98 and c["mean_corr"] > 0.999 and c["nll_corr"] > 0.999 and c["nll_mae"] < 0.01,
            "base overlap or NLL failed: %s" % c)


def header(role, w, hashes):
    return {"dataset": sc.DS, "writer": w, "role": role, "model": IDS[L if role == "base" else I],
            "layers": list(LAYERS[role]), "scores": hashes, "code": signature()}


def extract(role, w, seqs, toks, man, scores, hashes, model, device, out, features):
    name = tag(role, w)
    dst = features / (name + ".npz")
    receipt = out / (name + ".npz")
    require(not dst.exists() and not receipt.exists(), "output exists: " + name)
    start = time.monotonic()
    prompts, groups, rows = prepare(w, seqs, toks, man, scores)
    n, d = len(man["key"]), model.config.hidden_size
    store = allocate(n, d, role)
    overlap = np.empty((n, d), dtype=np.float16) if role == "base" else None
    values = np.full((n, 2), np.nan)
    for j, (q, items) in enumerate(groups.items(), 1):
        values[[r for r, _ in items]] = read_batch(model, prompts[q], items, toks[L].eos_token_id,
                                                   device, role, store, overlap)
        if j % 100 == 0:
            print(name, j, "/", len(groups), "questions, %.0fs" % (time.monotonic() - start), flush=True)
    rows["nll"], rows["entropy"] = values.T
    sc.check_rows(rows, man, False)
    require(all(np.isfinite(x).all() for x in store.values()), "missing/non-finite pooled features")
    meta = header(role, w, hashes)
    if role == "base":
        meta["control"] = validate_control(overlap, rows, scores["peer"], man)
    sc.save_new(dst, **store, key=man["key"], beam=man["beam"], prompt_id=man["prompt_id"])
    meta.update(feature_sha=sc.SHA(dst), revision=getattr(model.config, "_commit_hash", None),
                bytes=dst.stat().st_size, seconds=round(time.monotonic() - start, 1))
    sc.save_new(receipt, meta=json.dumps(meta, allow_nan=False), **rows)
    print(name, "ready", meta["bytes"], "bytes", meta.get("control"), flush=True)


def verified(out, manifests, scores, hashes):
    """Check the small receipts locally. Each CPU fit checks its large files against these hashes."""
    instr, meta, receipt_hash = {}, {}, {}
    for role, w in CELLS:
        name = tag(role, w)
        path = out / (name + ".npz")
        with np.load(path) as z:
            m = json.loads(z["meta"].item())
            require(all(m[k] == v for k, v in header(role, w, hashes).items()), "stale receipt " + name)
            rows = {k: z[k] for k in sc.FIELDS}
        sc.check_rows(rows, manifests[w], False)
        ref = scores[w]["writer" if w == L else "peer"]
        for k in ("ntok", "bytes", "eos", "changed"):
            require(np.array_equal(rows[k], ref[k]), "mismatched " + k)
        if role == "base":
            check_control(m["control"])
        else:
            instr[w] = rows
        require(m["bytes"] > 0 and len(m["feature_sha"]) == 64, "invalid feature metadata")
        meta[name], receipt_hash[name] = m, sc.SHA(path)
    require(meta[tag("instruct", Q)]["revision"] == meta[tag("instruct", L)]["revision"],
            "Instruct model revisions differ")
    return instr, meta, receipt_hash


def self_test():
    import torch
    from types import SimpleNamespace
    assert (OLD, MATCH, LAST, END) == (16, 19, 24, 28)
    class Toy:
        def __call__(self, ids, **kw):
            assert kw["output_hidden_states"] and not kw["use_cache"]
            h = torch.stack([ids, ids * 2], dim=-1).float()
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 8).float(),
                                   hidden_states=[i * h for i in range(33)])
    items = [(1, [2, 3]), (0, [4])]
    both = {}
    for role in LAYERS:
        store = allocate(2, 2, role)
        overlap = np.zeros((2, 2))
        both[role] = read_batch(Toy(), [6, 7], items, 0, "cpu", role, store, overlap)
        if role == "base":
            assert np.array_equal(overlap[:, 0], [96, 72])
            assert store["core"].shape == store["v95"].shape == (2, 3, 2)
            assert store["core"][1, 0, 0] == 75
        else:
            assert store["core"].shape == (2, 12, 2) and store["v95"].shape == (2, 11, 2)
            assert store["core"][1, 0, 0] == 48
        assert store["core"][0, -1, 0] == 108 and store["v95"][0, -1, 0] == 4
    np.testing.assert_array_equal(both["base"], both["instruct"])
    print("PASS: matched depth, layer 24 boundary, update alignment, padding, row order, same causal scores")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--role", choices=LAYERS)
    op.add_argument("--self-test", action="store_true")
    op.add_argument("--check-inputs", action="store_true")
    op.add_argument("--verify", action="store_true")
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--data-dir", type=Path, default=sc.DATA)
    p.add_argument("--prov-dir", type=Path, default=sc.PROV)
    args = p.parse_args()
    if args.self_test:
        return self_test()
    seqs, man, scores, hashes = inputs(args.data_dir, args.prov_dir, sc.OUT)
    if args.verify:
        _, meta, receipts = verified(OUT, man, scores, hashes)
        print(meta[tag("base", Q)]["control"])
        print("Verified:", *receipts.values())
        return
    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(str(args.tokenizer_dir / m) if args.tokenizer_dir else IDS[m],
                                             local_files_only=True) for m in IDS}
    if args.check_inputs:
        for w in (Q, L):
            prepare(w, seqs, toks, man[w], scores[w])
        print("PASS: same Base and Instruct vocabulary, prompts, answers, end tokens and row identities")
        return
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(IDS[L if args.role == "base" else I], local_files_only=True,
                                                dtype=torch.bfloat16).eval().to("cuda")
    require(model.config.num_hidden_layers == s64.N_BLOCKS[L], "wrong reader depth")
    for role, w in CELLS:
        if role == args.role:
            extract(role, w, seqs, toks, man[w], scores[w], hashes, model, "cuda", OUT, FEATURES)


if __name__ == "__main__":
    main()
