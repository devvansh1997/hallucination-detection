"""Refit LOTUS on ACT fitting rows for both token boundaries and both depths."""
import argparse
import importlib
import json
import time

import numpy as np

p = importlib.import_module("112_actvit_protocol")
depth, inp, require = p.depth, p.inp, p.require
SPANS = ("fit", "matched")


def project(raw, train, seed):
    """Original LOTUS ranks, scaling and projection. No fitted factors written to disk."""
    parts = {d: [] for d in depth.DEPTHS}
    for j, (key, rl, rd) in enumerate(depth.SPEC):
        x = depth.scaled_stream(raw, key, train)
        for d in depth.DEPTHS:
            a = x if d == "all" else np.ascontiguousarray(x[:, 15:24-int(key == "velocity")])
            ul, ud = depth.s43.compute_ul_ud_randomized(a[train], rl, rd, seed+j)
            core = np.concatenate([depth.s26.project_core(a[i:i+256], ul, ud)
                                   for i in range(0, len(a), 256)])
            parts[d].append(core.reshape(len(a), rl*rd))
            del a, ul, ud
        del x
    return {d: np.concatenate(parts[d], axis=1) for d in parts}


def fit_split(raw, man, seed):
    train, _, test = p.split(man, seed)
    out = {}
    for d, z in project(raw, train, seed).items():
        require(z.shape == (len(man["label"]), 896) and np.isfinite(z).all(), "invalid projection")
        s = depth.s26.fit_eval("RF", z[train], man["label"][train], z[test], seed)
        require(s.shape == test.shape and np.isfinite(s).all(), "invalid LOTUS predictions")
        out[d] = s
    return out


def original_inputs(cell, seed):
    with np.load(depth.part(cell, seed), allow_pickle=False) as z:
        return json.loads(str(z["meta"]))["inputs"]


def verify():
    """Compute-node input audit. Read checkpoint metadata without loading generator weights."""
    from transformers import AutoConfig
    p.preflight()
    _, constants, _ = p.upstream()
    for cell in p.CELLS:
        folder, _ = inp.names(cell)
        config = AutoConfig.from_pretrained(inp.sc.IDS[folder], local_files_only=True)
        width = list(constants.FEATURE_DIMS.values())[p.adapter(cell)]
        require(config.hidden_size == width, "model and adapter disagree")
        sources = inp.stamps(inp.files(cell))
        require(all(original_inputs(cell, seed) == sources for seed in depth.SEEDS),
                "original full-span sources changed")
        print(cell, "checkpoint config and full-span sources verified")


def run(cell):
    man = inp.source(cell)
    folder = p.OUT / cell
    info = json.loads((folder / "states.json").read_text())
    p.check_features(info, cell, man)
    files = {"fit": inp.files(cell), "matched": [folder / "matched.npz"]}
    sources = inp.stamps(files["fit"])
    scores = {seed: {} for seed in depth.SEEDS}
    for seed in depth.SEEDS:
        p.checked_reference(cell, seed, man)
        require(original_inputs(cell, seed) == sources, "original full-span sources changed")
        require(not (folder / str(seed) / "controls.npz").exists(), "controls already exist")
    for span in SPANS:
        paths = files[span]
        before = inp.stamps(paths)
        if span == "matched":
            require(inp.sc.SHA(paths[0]) == info["matched"], "matched summary checksum mismatch")
        raw = inp.read_features(paths, man)
        print(cell, span, raw["core"].shape, flush=True)
        for seed in depth.SEEDS:
            start = time.monotonic()
            for d, values in fit_split(raw, man, seed).items():
                scores[seed][span + "_" + d] = values
            print(cell, span, seed, "seconds", round(time.monotonic()-start, 1), flush=True)
        del raw
        require(before == inp.stamps(paths), "LOTUS features changed")
    for seed in depth.SEEDS:
        train, valid, test = p.split(man, seed)
        meta = dict(seed=seed, features=info, inputs=sources, code=p.signature(),
                    reference=inp.sc.SHA(depth.part(cell, seed)))
        inp.sc.save_new(folder / str(seed) / "controls.npz", meta=json.dumps(meta), row=test,
                        train=train, valid=valid, **scores[seed],
                        **{k: man[k][test] for k in ("prompt_id", "label", "key", "beam")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--cell", choices=p.CELLS)
    target.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        run(args.cell)
