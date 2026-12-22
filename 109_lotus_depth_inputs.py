"""Check pinned generations and prepare missing all-block summaries for LOTUS."""
import argparse
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

sc = importlib.import_module("101_answer_probabilities")
pool = importlib.import_module("57_extract_all_layers")
require = sc.require
BASE = sc.ROOT.parent / "data-alllayers"
EXTRA = sc.ROOT.parent / "data-lotus-depth"
OUT = sc.ROOT / "results/lotus_depth"
LOCK = sc.ROOT / "docs/wave3/reader_grid_inputs.sha256"
FROZEN = {f: h for h, f in (line.split() for line in LOCK.read_text().splitlines())}
MODELS = {m["folder"][0]: m["folder"] for m in sc.CONFIG["models"]
          if m["folder"] + "/truthfulqa_sequences_v1.pt" in FROZEN}
DATASETS = {"t": "truthfulqa", "y": "tydiqa_gp", "n": "nq_open"}
SIZES = {"t": 817, "y": 440, "n": 3610}
ORIGINAL = [m + d for m in "qlf" for d in "ty"]
NQ = [m + "n" for m in "qlf"]
CELLS = ORIGINAL + NQ
require(set(MODELS) == set("qlf") and set(DATASETS.values()) <=
        {d["name"] for d in sc.CONFIG["datasets"]}, "check model and dataset config")


def names(cell):
    require(cell in CELLS, "unknown cell")
    return MODELS[cell[0]], DATASETS[cell[1]]


def source(cell, data=sc.DATA):
    import torch
    model, dataset = names(cell)
    rel = model + "/" + dataset + "_sequences_v1.pt"
    require(sc.SHA(data / rel) == FROZEN[rel], "source hash mismatch: " + rel)
    seq = torch.load(data / rel, weights_only=False, map_location="cpu")
    man = sc.s97.build_manifest(seq)
    p, y = man["prompt_id"], man["label"]
    q, counts = np.unique(p, return_counts=True)
    require(np.array_equal(q, np.arange(SIZES[cell[1]]))
            and np.all(counts == sc.BEAMS) and np.all(man["n_tokens"] > 0)
            and np.isin(y, [0, 1]).all(), "row coverage or labels: " + rel)
    known = np.bincount(p, weights=(y == 0)) > 0
    require(np.array_equal(seq["all_is_known"], known), "known mismatch: " + rel)
    man.update(known=known, sha=FROZEN[rel])
    return man


def main_path(root, cell):
    m, ds = names(cell)
    return root / m / (ds + "_alllayers.npz")


def files(cell, base=BASE, extra=EXTRA):
    main = main_path(base, cell)
    return paths(main if main.exists() else main_path(extra, cell))


def paths(main):
    with np.load(main, allow_pickle=False) as a:
        return [main] if "v95" in a.files else [main, main.with_name(main.stem + "_velocity.npz")]


def stamps(inputs):
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in inputs]


def read_features(inputs, man):
    """57 stores rows grouped by question. Restore original order for both files."""
    raw = {}
    rows = None
    before = stamps(inputs)
    for path in inputs:
        with np.load(path, allow_pickle=False) as a:
            r = a["beam_row"]
            require(np.issubdtype(r.dtype, np.integer)
                    and np.array_equal(np.sort(r), np.arange(len(man["label"]))), "incomplete beam rows")
            require(rows is None or np.array_equal(rows, r), "split streams have different row order")
            rows = r
            for key in ("label", "prompt_id"):
                require(np.array_equal(a[key], man[key][rows]), "all-layer mismatch: " + key)
            if "layer_index" in a:
                require(np.array_equal(a["layer_index"], np.arange(len(a["layer_index"]))), "bad layer index")
            for key in ("core", "q95", "q05", "v95", "v05"):
                if key not in a:
                    continue
                x = a[key]
                require(key not in raw and x.ndim == 3 and x.shape[0] == len(rows), "invalid stream " + key)
                require(all(np.isfinite(x[i:i+256]).all() for i in range(0, len(x), 256)),
                        "nonfinite " + key)
                raw[key] = x if np.array_equal(rows, np.arange(len(rows))) else x[np.argsort(rows)]
                del x
    n, h, d = raw["core"].shape
    require(h >= 25 and d >= 64, "cannot reconstruct original LOTUS window")
    for k in ("q95", "q05", "v95", "v05"):
        require(raw[k].shape == (n, h - int(k.startswith("v")), d), "wrong shape " + k)
    require(before == stamps(inputs), "inputs changed while reading")
    return raw


def extract(cell):
    """57 writes to a temporary directory. Expose the complete NPZ last."""
    man = source(cell)
    m, ds = names(cell)
    dst = main_path(EXTRA, cell)
    require(not main_path(BASE, cell).exists() and not dst.exists(), "features already exist")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        # Largest NQ-Open tensor set is 46.1 GiB in RAM on Falcon-H1.
        limit_gib = 52 if cell in NQ else 24
        pool.run(ds, m, str(sc.DATA), tmp, "cuda", "bfloat16", limit_gib, None, 25, pool.STREAMS)
        p = main_path(Path(tmp), cell)
        meta = json.loads(p.with_suffix(".json").read_text())
        require(meta["n_beams"] == len(man["label"]) and meta["n_empty_completions"] == 0
                and not any(meta["nonfinite_entries"].values()), "extraction failed integrity checks")
        meta.update(sequence_sha256=man["sha"], extraction_sha256=sc.SHA(Path(pool.__file__)))
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        os.link(p.with_suffix(".json"), dst.with_suffix(".json"))
        os.link(p, dst)


def wait_newton(cell, job):
    """Slurm clusters share files but do not share job IDs or dependencies."""
    status = OUT / "jobs" / ("ld-x-%s_%d.status" % (cell, job))
    deadline = time.monotonic() + (119 if cell in NQ else 47) * 3600
    while not status.exists():
        require(time.monotonic() < deadline, "Newton completion marker timeout")
        time.sleep(45)
    require(status.read_text().strip() == "0", "Newton failed: " + str(job))
    require(main_path(EXTRA, cell).is_file(), "no atomic feature publication")
    if cell in NQ:
        meta = json.loads(main_path(EXTRA, cell).with_suffix(".json").read_text())
        m, ds = names(cell)
        require(meta["sequence_sha256"] == FROZEN[m + "/" + ds + "_sequences_v1.pt"]
                and meta["extraction_sha256"] == sc.SHA(Path(pool.__file__))
                and meta["model_folder"] == m and meta["dataset"] == ds
                and meta["n_beams"] == SIZES["n"] * sc.BEAMS
                and meta["n_empty_completions"] == 0 and not any(meta["nonfinite_entries"].values()),
                "invalid NQ extraction metadata")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "extract", "wait"])
    p.add_argument("cell", choices=CELLS)
    p.add_argument("--data", type=Path, default=sc.DATA)
    p.add_argument("--job", type=int)
    a = p.parse_args()
    if a.mode == "wait":
        require(a.job and a.job > 0, "need a Newton job ID")
        wait_newton(a.cell, a.job)
    elif a.mode == "extract":
        extract(a.cell)
    else:
        man = source(a.cell, a.data)
        print(a.cell, names(a.cell), len(man["label"]), "answers,", man["known"].sum(), "known")


if __name__ == "__main__":
    main()
