"""TruthfulQA access pilot, stage 1. Score both writers once per model, offline.

One GPU job per scorer. Preserve the token streams used for the corresponding
hidden states (94 for self, 65 for the other model). Only small row summaries
leave the GPU job. See docs/wave3/probability_access.md.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

s65 = importlib.import_module("65_extract_cross_read")
s97 = importlib.import_module("97_provenance_check")
ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
DATA = ROOT / CONFIG["output"]["data_dir"]
OUT = ROOT / "results/probability_access"
PROV = ROOT / "results/provenance_v3"
DS = "truthfulqa"
MODELS = s97.MODELS
IDS = {m["folder"]: m["id"] for m in CONFIG["models"] if m["folder"] in MODELS}
CAP = CONFIG["generation"]["max_new_tokens"]
BEAMS = CONFIG["generation"]["num_return_sequences"]
SHA = s97.sha256_file
FIELDS = ("key", "prompt_id", "beam", "ntok", "bytes", "eos", "changed", "nll", "entropy")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signature():
    return {p.name: SHA(p) for p in (Path(__file__), Path(s65.__file__), Path(s97.__file__), ROOT / "config.yaml")}


def save_new(path, **arrays):
    """Publish a complete file once, even when two submissions race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez_compressed(f, **arrays)
            f.close()
            os.link(f.name, path)
        finally:
            os.unlink(f.name)


def load_inputs(data, prov):
    import torch
    seqs, manifests, digests = {}, {}, {}
    require(DS in [d["name"] for d in CONFIG["datasets"]] and set(IDS) == set(MODELS), "config mismatch")
    for writer in MODELS:
        path = data / writer / (DS + "_sequences_v1.pt")
        report = json.loads((prov / ("provenance_%s.json" % writer)).read_text())
        cell = report["cells"][DS]
        require(report["check_version"] == 3 and report["model_id"] == IDS[writer] and cell["pass"],
                "missing passing v3 audit for " + writer)
        digests[writer] = SHA(path)
        require(digests[writer] == cell["inputs_sha256"]["sequences"], "changed sequences for " + writer)
        seq = torch.load(path, map_location="cpu", weights_only=False)
        man = s97.build_manifest(seq)
        with np.load(prov / ("manifest_%s_%s.npz" % (writer, DS))) as ref:
            for k, v in man.items():
                require(np.array_equal(ref[k], v), writer + " v3 mismatch in " + k)
            man["nll"] = ref["nll"]
        q, counts = np.unique(man["prompt_id"], return_counts=True)
        require(len(q) == 817 and np.all(counts == BEAMS) and np.isfinite(man["nll"]).all(),
                "incomplete pilot rows for " + writer)
        seqs[writer], manifests[writer] = seq, man
    return seqs, manifests, digests


def tokenizers(directory=None):
    from transformers import AutoTokenizer
    return {m: AutoTokenizer.from_pretrained(str(directory / m) if directory else IDS[m], local_files_only=True)
            for m in MODELS}


def prepare(writer, scorer, seqs, toks, man):
    """Return grouped (prompt, answer) ids in the scorer's vocabulary and row metadata."""
    seq, src, dst = seqs[writer], toks[writer], toks[scorer]
    prompts = s65.prompt_ids_by_question(seqs[scorer])
    bad = s65.check_same_questions(prompts, s65.prompt_ids_by_question(seq), dst, src)
    require(not bad, "mismatched question prompts: %s" % bad[:5])
    groups = {}
    records = []
    for i, q in enumerate(man["prompt_id"]):
        native = s97.ids_of(seq["input_ids"][i])[int(seq["prompt_len"][i]):].tolist()
        text = src.decode(native, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rebuilt, eos = s65.reader_answer_ids(native, src, src)
        ids = native if writer == scorer else s65.reader_answer_ids(native, src, dst)[0]
        decoded = dst.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        require(text and ids and prompts[q] and decoded == text and text.strip() == seq["decoded_text"][i],
                "empty or changed completion at row %d for %s" % (i, writer))
        require((ids[-1] == dst.eos_token_id) == eos, "changed EOS at row %d" % i)
        records.append((len(ids), len(text.encode("utf-8")), eos, rebuilt != native))
        groups.setdefault(int(q), []).append((i, ids))
    rows = {k: man[k] for k in ("key", "prompt_id", "beam")}
    rows.update(zip(("ntok", "bytes", "eos", "changed"), np.asarray(records, dtype=np.int64).T))
    print("%s reads %s: %d prompts, %d answers, %d tokens, %d EOS, %d noncanonical writer rows" %
          (scorer, writer, len(groups), len(records), rows["ntok"].sum(), rows["eos"].sum(),
           rows["changed"].sum()), flush=True)
    return prompts, groups, rows


def batch(model, prompt, answers, pad, device):
    """At time t-1 evaluate token t and entropy of its full predictive distribution."""
    import torch
    lengths = [len(a) for a in answers]
    start, width = len(prompt), len(prompt) + max(lengths)
    ids = torch.full((len(answers), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, answer in enumerate(answers):
        end = start + len(answer)
        ids[i, :end] = torch.as_tensor(prompt + answer)
        mask[i, :end] = 1
    ids, mask = ids.to(device), mask.to(device)
    with torch.inference_mode():
        logits = model(ids, attention_mask=mask, use_cache=False).logits
        ix = mask[:, start:].nonzero(as_tuple=True)
        targets = ids[ix[0], start + ix[1]]
        pieces = []
        for idx in torch.arange(len(targets), device=device).split(128):
            scores = logits[ix[0][idx], start - 1 + ix[1][idx]].float().log_softmax(dim=-1)
            nll = -scores.gather(1, targets[idx, None]).squeeze(1)
            entropy = -(scores.exp() * scores).sum(dim=-1)
            pieces.append(torch.stack([nll, entropy], dim=-1))
        values = torch.cat(pieces).cpu().numpy()
    return np.stack([a.mean(axis=0, dtype=np.float64) for a in np.split(values, np.cumsum(lengths)[:-1])])


def check_rows(rows, man, own):
    for k in FIELDS:
        x = rows[k]
        require(x.shape == man["key"].shape, "bad shape for " + k)
        if k in ("key", "prompt_id", "beam"):
            require(np.array_equal(x, man[k]), "misaligned " + k)
        else:
            require(np.isfinite(x).all() and (x >= 0).all(), "invalid " + k)
    require((rows["ntok"] > 0).all() and (rows["bytes"] > 0).all(), "empty answer")
    require(all(np.isin(rows[k], [0, 1]).all() for k in ("changed", "eos")), "bad answer flags")
    if own:
        require(np.array_equal(rows["ntok"], man["n_tokens"]), "writer token counts changed")
        delta = np.abs(rows["nll"] - man["nll"])
        corr = float(np.corrcoef(rows["nll"], man["nll"])[0, 1])
        stats = {"corr": corr, "mae": float(delta.mean()), "max_abs": float(delta.max()),
                 "above_1e-4": int((delta > 1e-4).sum())}
        # The v3 NLLs were measured on H100 SXM. Newton normal has H100 PCIe.
        require(corr > 0.999 and delta.mean() < 0.01, "writer NLL replay failed: %s" % stats)
        return stats


def score_path(out, scorer):
    return out / ("score_%s.npz" % scorer)


def run(scorer, seqs, manifests, digests, out):
    import torch
    from transformers import AutoModelForCausalLM
    dst = score_path(out, scorer)
    require(not dst.exists(), "already exists: %s" % dst)
    t0 = time.monotonic()
    toks = tokenizers()
    model = AutoModelForCausalLM.from_pretrained(IDS[scorer], local_files_only=True, dtype=torch.bfloat16)
    model = model.eval().to("cuda")
    meta = {"dataset": DS, "scorer": scorer, "inputs": digests, "models": IDS, "code": signature(),
            "gpu": torch.cuda.get_device_name(), "revision": getattr(model.config, "_commit_hash", None)}
    arrays = {}
    for writer in sorted(MODELS, key=lambda m: m != scorer):
        man = manifests[writer]
        prompts, groups, rows = prepare(writer, scorer, seqs, toks, man)
        values = np.full((len(man["key"]), 2), np.nan)
        for j, (q, group) in enumerate(groups.items(), 1):
            idx, answers = zip(*group)
            values[list(idx)] = batch(model, prompts[q], answers, toks[scorer].eos_token_id, "cuda")
            if j % 100 == 0:
                print("%d/%d questions (%.0fs)" % (j, len(groups), time.monotonic() - t0), flush=True)
        rows["nll"], rows["entropy"] = values.T
        replay = check_rows(rows, man, writer == scorer)
        if replay:
            meta["replay"] = replay
            print("self replay", replay, flush=True)
        arrays.update({writer + "__" + k: v for k, v in rows.items()})
    meta["elapsed_s"] = round(time.monotonic() - t0, 1)
    save_new(dst, meta=json.dumps(meta, allow_nan=False), **arrays)
    print(dst, SHA(dst), meta, flush=True)


def verified(out, manifests, digests):
    """Verify both whole score files on the workstation and again inside each CPU fit."""
    scores, checksums = {w: {} for w in MODELS}, {}
    for scorer in MODELS:
        p = score_path(out, scorer)
        checksums[scorer] = SHA(p)
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            require(meta["dataset"] == DS and meta["scorer"] == scorer and meta["models"] == IDS and
                    meta["code"] == signature() and meta["inputs"] == digests, "stale or wrong scores: %s" % p)
            for w in MODELS:
                rows = {k: z[w + "__" + k] for k in FIELDS}
                replay = check_rows(rows, manifests[w], w == scorer)
                if replay:
                    print(scorer, "self replay", replay, flush=True)
                scores[w]["writer" if w == scorer else "peer"] = rows
    for w, by in scores.items():
        for k in ("bytes", "eos", "changed"):
            require(np.array_equal(by["writer"][k], by["peer"][k]), w + " scorer disagreement on " + k)
    return scores, checksums


def self_test():
    import torch
    from types import SimpleNamespace

    class Toy:
        def __call__(self, ids, attention_mask, use_cache):
            assert attention_mask.tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
            # Each token predicts itself with p=1/2 and the two others with p=1/4.
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 3).float() * np.log(2))

    vals = batch(Toy(), [0, 1], [[1, 2], [2]], 2, "cpu")
    np.testing.assert_allclose(vals, np.log(2) * np.array([[1.5, 1.5], [2, 1.5]]), rtol=1e-6)
    rows = {k: np.array([1, 2, 3]) for k in FIELDS}
    rows["eos"] = rows["changed"] = np.array([0, 1, 0])
    man = dict(rows, n_tokens=rows["ntok"])
    check_rows(rows, man, True)
    for k in ("key", "beam", "nll", "ntok"):
        try:
            check_rows(dict(rows, **{k: rows[k][::-1]}), man, True)
        except ValueError:
            continue
        raise AssertionError("permuted %s passed" % k)
    print("PASS: causal shift, entropy, EOS, padding, row order and self replay")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    op = a.add_mutually_exclusive_group(required=True)
    op.add_argument("--scorer", choices=MODELS)
    op.add_argument("--check-inputs", action="store_true")
    op.add_argument("--verify", action="store_true")
    op.add_argument("--self-test", action="store_true")
    a.add_argument("--data-dir", type=Path, default=DATA)
    a.add_argument("--prov-dir", type=Path, default=PROV)
    a.add_argument("--out-dir", type=Path, default=OUT)
    a.add_argument("--tokenizer-dir", type=Path, help="optional local tokenizer copies for --check-inputs")
    args = a.parse_args()
    if args.self_test:
        return self_test()
    seqs, manifests, digests = load_inputs(args.data_dir, args.prov_dir)
    if args.check_inputs:
        toks = tokenizers(args.tokenizer_dir)
        for w in MODELS:
            for s in MODELS:
                prepare(w, s, seqs, toks, manifests[w])
    elif args.verify:
        _, checksums = verified(args.out_dir, manifests, digests)
        print("Verified. Arguments for the fit stage:", *(checksums[m] for m in MODELS))
    else:
        run(args.scorer, seqs, manifests, digests, args.out_dir)


if __name__ == "__main__":
    main()
