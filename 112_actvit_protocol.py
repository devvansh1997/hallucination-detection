"""Inputs for ACT-ViT(s) on the existing LOTUS questions. No new generations."""
import argparse
import hashlib
import importlib
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
import yaml

depth = importlib.import_module("110_lotus_depth_fit")
inp, require = depth.inp, depth.require
ROOT = Path(__file__).resolve().parent
UPSTREAM = (ROOT.parent / "ACT-ViT").resolve()
OUT = ROOT / "results/actvit_matched"
CELLS = ("qt", "qy", "lt", "ly")
SEEDS = (0, 1, 2)
REVISION = "296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c"
SWEEP = "sweeps/1_15/ACT_ViT/Training_sweep_Qwen_TriviaQA.yaml"
# LF-normalized files from the authors' release. The two checkouts use different EOLs.
PINS = {
    "utils/Architectures.py": "789821cce252fcf27759ff5b78936201eacafd5315123de9ac099bd465c1b126",
    "utils/constants.py": "902a1c82c9af0cd64f440ea55f7596b050e2a4b653b27a1f7e6611c00d2e54af",
    "utils/dataset_preprocess.py": "da5680be9ac11dfd50921b6205e455af3bb067065fa9cc8a9aeccab59e5e6dd6",
    "utils/generation_utils.py": "dc16222a3fd812b19d4b9458720998260f8c7739181b9235f046d59b5f7ccfb7",
    SWEEP: "cf3d4766595410c55f007e92cad864a4710db6f22b8ae3c0f9b71666850709ae",
}
L, N, WIDTH, BATCH, EPOCHS = 8, 100, 4096, 128, 15
GRID_KEYS = ("hidden_dim", "num_layers", "weight_decay", "patch_size")


def grid():
    for path, ref in PINS.items():
        sha = hashlib.sha256((UPSTREAM / path).read_text().encode()).hexdigest()
        require(sha == ref, "ACT-ViT release mismatch: " + path)
    spec = yaml.safe_load((UPSTREAM / SWEEP).read_text())
    p = {k: v["values"] for k, v in spec["parameters"].items()}
    require(spec["method"] == "grid" and p["batch_size"] == [BATCH]
            and p["num_epochs"] == [EPOCHS] and p["seed"] == list(SEEDS)
            and p["lr"] == [0.001] and p["heads"] == [4] and p["dropout"] == [0.3],
            "unexpected released training recipe")
    choices = [dict(zip(GRID_KEYS, row)) for row in itertools.product(*(p[k] for k in GRID_KEYS))]
    require(len(choices) == 24, "incomplete search")
    return choices


def upstream():
    grid()
    require(version("vit-pytorch") == "1.8.9" and version("einops") == "0.8.0",
            "use ACT-ViT's pinned vit-pytorch and einops")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    modules = [importlib.import_module("utils." + n) for n in
               ("Architectures", "constants", "dataset_preprocess")]
    for m in modules:
        require(Path(m.__file__).resolve() == (UPSTREAM / "utils" / Path(m.__file__).name).resolve(),
                "wrong ACT-ViT import")
    return modules


def signature():
    names = [Path(__file__), ROOT / "113_actvit_search.py", ROOT / "config.yaml",
             Path(inp.__file__), Path(depth.__file__), Path(depth.s26.__file__), inp.LOCK]
    return {str(p.name): inp.sc.SHA(p) for p in names}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def split(man, seed):
    train, test = depth.split(man, seed)
    q, y = man["prompt_id"], man["label"]
    # Use the same 80:20 stratification principle, grouping all beams of each question.
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    a, b = next(folds.split(train, y[train], groups=q[train]))
    parts = (train[a], train[b], test)
    require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y))), "wrong row coverage")
    for x, z in itertools.combinations(parts, 2):
        require(not np.intersect1d(q[x], q[z]).size, "question leakage")
    for x in parts:
        require(np.unique(y[x]).size == 2, "degenerate train, validation or test fold")
    return parts


def checked_reference(cell, seed, man, root=inp.OUT):
    """Validate split identity before allowing either detector into the report."""
    path = depth.part(cell, seed, root)
    _, _, test = split(man, seed)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        require(meta["cell"] == cell and meta["seed"] == seed and meta["sha"] == man["sha"]
                and np.array_equal(z["row"], test), "wrong LOTUS fit")
        for k in ("key", "beam", "label", "prompt_id"):
            require(np.array_equal(z[k], man[k][test]), "mismatched LOTUS " + k)
        scores = {}
        for k in ("window", "all"):
            s = z[k + "_lotus_896_rf"]
            require(s.shape == test.shape and np.isfinite(s).all(), "invalid LOTUS score")
            scores[k] = s
    return scores


def project(man):
    # During generate() the first output state is the prompt. The state for the
    # final generated token is never requested. 39 keeps the terminal token.
    lengths = np.minimum(man["n_tokens"] - 1, N)
    require(np.all(lengths >= 0), "missing generated token")
    return np.r_[0, lengths.cumsum()]


def preflight(data=inp.sc.DATA):
    arch, constants, _ = upstream()
    require(constants.N_MAX == N and max(constants.FEATURE_DIMS.values()) == WIDTH, "shape mismatch")
    total = 0
    for cell in CELLS:
        m = inp.source(cell, data=data)
        offsets = project(m)
        size = int(offsets[-1]) * L * 2 * list(constants.FEATURE_DIMS.values())[adapter(cell)]
        total += size
        folds = []
        for seed in depth.SEEDS:
            checked_reference(cell, seed, m)
            a, b, t = split(m, seed)
            folds.append([len(x) for x in (a, b, t)])
        print(cell, inp.names(cell), "fit/val/test", folds, "zero-column answers",
              int((np.diff(offsets) == 0).sum()), "compact GB", round(size / 1e9, 2))
    print("Activation payload %.2f GB. %d fits. No training." %
          (total / 1e9, len(CELLS)*len(depth.SEEDS)*len(grid())*len(SEEDS)))


def adapter(cell):
    require(cell in CELLS, "unsupported model or task")
    # LLaMA-3.1 Base is a different checkpoint. Only the 4096-wide adapter slot is shared.
    return {"q": 2, "l": 1}[cell[0]]


def replay_states(states, j, start, end):
    require(0 <= start < end <= states[0].shape[1], "bad token span")
    return torch.stack([v[j, start:end-1] for v in states])


def pool_output(states, preprocess):
    """Apply the released preprocessing including zero padding of the layer axis."""
    layers, tokens, _ = states.shape
    x = preprocess.pad_activations_tensor(states, (layers // L + 1) * L, N, 0)
    y = preprocess.patch_down_sample(x, L_new=L, N_new=N, method="max_pool")
    # Empty outputs yield the all-zero input. Store only real columns losslessly.
    return y[:, :min(tokens, N)].permute(1, 0, 2).to(torch.float16)


def extract(cell):
    from transformers import AutoModel
    _, constants, preprocess = upstream()
    man = inp.source(cell)
    folder, ds = inp.names(cell)
    model_id = inp.sc.IDS[folder]
    seq = torch.load(inp.sc.DATA / folder / (ds + "_sequences_v1.pt"),
                     weights_only=False, map_location="cpu")
    width = list(constants.FEATURE_DIMS.values())[adapter(cell)]
    offsets = project(man)
    path = OUT / cell / "states.npy"
    require(not path.exists(), "activation file already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).eval().to("cuda")
    require(model.config.hidden_size == width, "wrong model width")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, torch.inference_mode():
        target = Path(tmp) / path.name
        packed = np.lib.format.open_memmap(target, mode="w+", dtype=np.float16,
                                           shape=(int(offsets[-1]), L, width))
        groups = np.argsort(man["prompt_id"], kind="stable").reshape(-1, inp.sc.BEAMS)
        for qi, rows in enumerate(groups):
            batch = [torch.as_tensor(seq["input_ids"][i], dtype=torch.long) for i in rows]
            ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
            mask = torch.arange(ids.shape[1])[None, :] < torch.tensor(list(map(len, batch)))[:, None]
            states = model(input_ids=ids.cuda(), attention_mask=mask.long().cuda(),
                           output_hidden_states=True, use_cache=False).hidden_states
            for j, r in enumerate(rows):
                s = replay_states(states, j, int(seq["prompt_len"][r]), len(batch[j]))
                a = pool_output(s, preprocess).cpu().numpy()
                require(len(a) == offsets[r+1]-offsets[r] and np.isfinite(a).all(), "invalid activation")
                packed[offsets[r]:offsets[r+1]] = a
            del states
            if qi % 50 == 0:
                print(cell, qi, "/", len(groups))
        packed.flush()
        del packed
        info = dict(cell=cell, model=model_id, seq=man["sha"], file=inp.sc.SHA(target),
                    code=signature(), revision=REVISION, torch=str(torch.__version__))
        save_json(path.with_suffix(".json"), info)
        os.link(target, path)


def read_states(cell, man):
    path = OUT / cell / "states.npy"
    info = json.loads(path.with_suffix(".json").read_text())
    require(info["seq"] == man["sha"] and info["cell"] == cell and
            info["revision"] == REVISION and info["code"] == signature()
            and info["file"] == inp.sc.SHA(path), "activation provenance failed")
    offsets = project(man)
    values = np.load(path, mmap_mode="c", allow_pickle=False)
    width = list(upstream()[1].FEATURE_DIMS.values())[adapter(cell)]
    require(values.dtype == np.float16 and values.shape == (offsets[-1], L, width),
            "wrong activation shape")
    return torch.from_numpy(values), offsets, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight", "extract"])
    parser.add_argument("--data", type=Path, default=inp.sc.DATA)
    parser.add_argument("--cell", choices=CELLS)
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight(args.data)
    else:
        require(args.cell and args.data == inp.sc.DATA, "extraction needs --cell and pinned data")
        extract(args.cell)
