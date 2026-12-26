"""Obtain B's missing features, offline, on the three pinned Falcon corpora."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

inp = importlib.import_module("109_lotus_depth_inputs")
s98 = importlib.import_module("98_text_evidence")
s92 = importlib.import_module("92_text_and_forest")
sc = inp.sc
s97, require = sc.s97, sc.require
OUT = sc.ROOT.parent / "results_dec26_strengthen" / "falcon"
IDS = ("key", "text_key", "prompt_id", "beam", "label", "n_tokens")


def check(row, man, dataset):
    for key in IDS:
        require(np.array_equal(row[key], man[key]), "wrong row identity " + key)
    require(row["nll"].shape == man["label"].shape and (row["nll"] >= 0).all(), "likelihood")
    require(list(row["evidence_names"]) == s98.evidence_names(dataset), "unexpected B features")
    require(row["evidence"].shape == (len(row["nll"]), len(row["evidence_names"])), "shape")
    require(np.array_equal(row["q_pid"], np.unique(man["prompt_id"])), "question index")
    require(len(row["a_emb"]) == len(row["nll"]) and len(row["q_emb"]) == len(row["q_pid"]),
            "embeddings")
    for k in ("nll", "evidence", "a_emb", "q_emb"):
        require(np.isfinite(row[k]).all(), "nonfinite " + k)


def run(cell):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from methods.perplexity import nll_per_beam
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    folder, ds = inp.names(cell)
    mid = next(m["id"] for m in sc.CONFIG["models"] if m["folder"] == folder)
    path = OUT / (cell + ".npz")
    require(not path.exists(), "refusing to overwrite")
    man = inp.source(cell)
    seq = torch.load(sc.DATA / folder / (ds + "_sequences_v1.pt"), map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    text = s97.text_checks(seq, tokenizer)
    require(text["pass"], "text mismatch " + str(text)[:500])
    print("Pinned rows and decoded text verified", cell, man["sha"])
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=True)
    model = model.eval().to("cuda")
    revision = getattr(model.config, "_commit_hash", None)
    pid = man["prompt_id"]
    ids = np.unique(pid)
    nll, ntok = nll_per_beam(s97._Bundle(model, seq, pid, ids, "cuda"))
    require(np.array_equal(ntok, man["n_tokens"]), "wrong span")
    replay = ids[np.linspace(0, len(ids)-1, 9, dtype=int)]
    mask = np.isin(pid, replay)
    repeat = s97.replay_nll_batched(model, seq, pid, replay, "cuda")
    err = float(np.max(np.abs(nll[mask] - repeat[mask])))
    require(err < s97.NLL_TOL, "NLL replay mismatch %g" % err)
    del model
    torch.cuda.empty_cache()
    print("Likelihoods and replay OK", err)
    tok, encoder = s92.load_encoder()
    rows = s98.compute(seq, man, ds, tokenizer, "cuda",
                       encode=lambda texts: s92.encode(texts, tok, encoder),
                       reader=s98.run_reader, nli=s98.run_nli)
    rows.update({k: man[k] for k in IDS}, nll=nll)
    check(rows, man, ds)
    meta = dict(cell=cell, seq=man["sha"], model=mid, revision=revision, replay_max_abs=err,
                replay_questions=replay.tolist(), encoder=s92.ENCODER, qa=s98.QA_READER, nli=s98.NLI_MODEL,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=sc.ROOT, text=True).strip(),
                job=os.getenv("SLURM_JOB_ID"), torch=str(torch.__version__), code=sc.SHA(__file__),
                device=torch.cuda.get_device_name(), text=s98.SCRIPT_SHA256)
    sc.save_new(path, meta=json.dumps(meta, allow_nan=False), **rows)
    print("Saved", path, sc.SHA(path), rows["evidence"].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=["ft", "fy", "fn"])
    run(parser.parse_args().cell)
