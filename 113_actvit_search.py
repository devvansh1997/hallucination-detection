"""ACT-ViT(s) released grid, grouped outer and inner splits, one test pass per winner."""
import argparse
import gc
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader
from transformers import get_scheduler, set_seed

p = importlib.import_module("112_actvit_protocol")
require = p.require


def make_model(config, device):
    require(config in p.grid(), "unregistered ACT-ViT configuration")
    args = SimpleNamespace(probe_model="ACT-Vit-foundation", heads=4, dropout=0.3, pool="cls",
                           **config)
    return p.upstream()[0].get_model(args, (p.L, p.N, p.WIDTH), p.WIDTH).to(device)


class Batches:
    """Reconstruct the upstream zero-padded fp16 input in a single allocation."""
    def __init__(self, values, offsets, cell, device):
        self.values, self.offsets = values, offsets
        self.index, self.device = p.adapter(cell), device
        self.width = values.shape[-1]
        require(values.dtype == torch.float16 and values.shape[1] == p.L and
                self.width <= p.WIDTH and offsets[0] == 0 and offsets[-1] == len(values)
                and np.all((np.diff(offsets) >= 0) & (np.diff(offsets) <= p.N)), "invalid packing")

    def get(self, rows):
        # Group nonzero columns into one host-to-device copy. The original
        # array and this allocation both fit on a training node's host RAM.
        rows = np.asarray(rows)
        lens = self.offsets[rows+1] - self.offsets[rows]
        dst = np.repeat(np.arange(len(rows)), lens)
        col = np.arange(len(dst)) - (lens.cumsum()-lens)[dst]
        src = self.offsets[rows][dst] + col
        batch = torch.zeros((len(rows), p.L, p.N, p.WIDTH), device=self.device,
                            dtype=torch.float16)
        batch[torch.as_tensor(dst, device=self.device), :, torch.as_tensor(col, device=self.device),
              :self.width] = self.values[src].to(self.device)
        return batch, torch.full((len(rows),), self.index, dtype=torch.long, device=self.device)


def build_optimizer(model, weight_decay, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=weight_decay)
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=int(0.1*steps),
                          num_training_steps=steps)
    return opt, sched


def train_batch(model, x, correct, opt, sched):
    opt.zero_grad()
    pred = model(*x).reshape(-1)
    loss = torch.nn.functional.binary_cross_entropy(pred, correct.float())
    loss.backward()
    opt.step()
    sched.step()
    return loss.detach()


@torch.no_grad()
def predict(model, batches, loader):
    model.eval()
    scores = torch.cat([model(*batches.get(ids)).reshape(-1).cpu() for ids in loader])
    require(torch.isfinite(scores).all().item(), "nonfinite ACT-ViT predictions")
    return scores.numpy().astype(np.float64)


CRITERIA = ("pooled", "within")


def validation_pairs(labels, prompts):
    """Indices in the validation loader, with correctness as the positive class."""
    require(np.isin(labels, (0, 1)).all(), "hidden test labels in validation")
    correct, wrong = np.nonzero((prompts[:, None] == prompts[None, :])
                                & (labels[:, None] < labels[None, :]))
    require(len(correct) > 0, "validation has no mixed questions")
    return correct, wrong


def validation_scores(labels, prob, pairs):
    diff = prob[pairs[0]] - prob[pairs[1]]
    return {"pooled": float(roc_auc_score(1-labels, prob)),
            "within": float(np.mean((diff > 0) + .5*(diff == 0)))}


def train_seed(config, seed, batches, labels, train, valid, pairs, epochs=p.EPOCHS, batch=p.BATCH):
    # One optimization trajectory. Both epoch choices use the same validation predictions.
    set_seed(seed)
    loader = DataLoader(np.arange(len(train)), batch_size=batch, shuffle=True)
    val_loader = DataLoader(valid, batch_size=batch, shuffle=False)
    model = make_model(config, batches.device)
    opt, sched = build_optimizer(model, config["weight_decay"], epochs*len(loader))
    correct = torch.as_tensor(1-labels[train], dtype=torch.float32, device=batches.device)
    best, states = {}, {}
    for ep in range(1, epochs+1):
        model.train()
        for ids in loader:
            train_batch(model, batches.get(train[ids.numpy()]), correct[ids], opt, sched)
        prob = predict(model, batches, val_loader)
        snapshot = None
        for name, auc in validation_scores(labels[valid], prob, pairs).items():
            require(np.isfinite(auc), "nonfinite validation AUC")
            if name not in best or auc > best[name]["val_auc"]:
                best[name] = dict(epoch=ep, val_auc=auc)
                if snapshot is None:
                    snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                states[name] = snapshot
    return dict(seed=seed, **best), states


def winners(history):
    # Extend the authors' joint best-run rule to this single-dataset grid.
    require([h["config"] for h in history] == p.grid()[:len(history)] and
            0 < len(history) <= 24, "wrong grid or order")
    maxima = {name: [] for name in CRITERIA}
    for h in history:
        runs = h["runs"]
        require([r["seed"] for r in runs] == list(p.SEEDS), "incomplete validation seeds")
        for name in CRITERIA:
            require(all(name in r and 0 <= r[name]["val_auc"] <= 1 and
                        1 <= r[name]["epoch"] <= p.EPOCHS for r in runs), "invalid validation results")
            maxima[name].append(max(r[name]["val_auc"] for r in runs))
    return {name: int(np.argmax(scores)) for name, scores in maxima.items()}


def save_progress(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(payload, f)
    os.replace(f.name, path)


def search(batches, y, train, valid, pairs, folder, stamp):
    history, best_states = [], {}
    path = folder / "progress.pt"
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        require(old["stamp"] == stamp and old["best"] == winners(old["history"]),
                "stale search checkpoint")
        history, best_states = old["history"], old["states"]
        del old
    for idx, config in enumerate(p.grid()):
        if idx < len(history):
            continue
        records, states = [], []
        for seed in p.SEEDS:
            start = time.monotonic()
            stats, state = train_seed(config, seed, batches, y, train, valid, pairs)
            records.append(stats)
            states.append(state)
            print("setting", idx, stats, "seconds", round(time.monotonic()-start, 1), flush=True)
        history.append(dict(config=config, runs=records))
        best = winners(history)
        for name in CRITERIA:
            if idx == best[name]:
                best_states[name] = [run[name] for run in states]
        save_progress(path, dict(stamp=stamp, history=history, best=best, states=best_states))
        del states, state
    require(len(history) == 24 and all(len(best_states[k]) == len(p.SEEDS) for k in CRITERIA),
            "incomplete sweep")
    return history, best_states


def selected_scores(history, states, batches, test):
    require(len(history) == 24 and all(len(states[k]) == len(p.SEEDS) for k in CRITERIA),
            "test locked until sweep is complete")
    best = winners(history)
    loader = DataLoader(test, batch_size=p.BATCH, shuffle=False)
    result = {}
    for name, idx in best.items():
        model = make_model(history[idx]["config"], batches.device)
        out = []
        for state in states[name]:
            model.load_state_dict(state)
            # The upstream label is 1 for correct. The LOTUS risk is 1 for incorrect.
            out.append(1.0 - predict(model, batches, loader))
        result["risk_" + name] = np.stack(out)
        del model
    return result


def fit(cell, seed):
    man = p.inp.source(cell)
    p.checked_reference(cell, seed, man)
    train, valid, test = p.split(man, seed)
    values, offsets, info = p.read_states(cell, man)
    batches = Batches(values, offsets, cell, "cuda")
    stamp = dict(features=info, seed=seed, torch=str(torch.__version__),
                 transformers=version("transformers"), sklearn=version("scikit-learn"),
                 code=p.signature(), reference=p.inp.sc.SHA(p.depth.part(cell, seed, p.ref_root(cell))))
    folder = p.OUT / cell / str(seed)
    folder.mkdir(exist_ok=True)
    target = folder / "scores.npz"
    require(not target.exists(), "completed scores already exist")
    labels = man["label"].astype(int).copy()
    labels[test] = -1
    pairs = validation_pairs(labels[valid], man["prompt_id"][valid])
    history, states = search(batches, labels, train, valid, pairs, folder, stamp)
    scores = selected_scores(history, states, batches, test)
    meta = dict(stamp=stamp, history=history, best=winners(history), training_seeds=p.SEEDS)
    p.inp.sc.save_new(target, meta=json.dumps(meta, allow_nan=False), row=test, train=train,
                      valid=valid, **scores, **{k: man[k][test] for k in
                      ("prompt_id", "label", "key", "beam")})
    print("finished", target, "selected", meta["best"])


def profile():
    """Newton only. Synthetic states and labels, no model downloads or real scores."""
    require(torch.cuda.is_available(), "H100 profiling requires CUDA")
    path = p.OUT / "profile.json"
    require(not path.exists(), "profile exists")
    p.preflight()
    steps, details = [], []
    for cell in p.CELLS:
        man = p.inp.source(cell)
        for seed in p.depth.SEEDS:
            train, valid, test = p.split(man, seed)
            steps.append([len(range(0, len(idx), p.BATCH)) for idx in (train, valid, test)])
    train_steps, val_steps, test_steps = np.sum(steps, axis=0).tolist()
    shapes = set()
    for config in p.grid():
        key = config["hidden_dim"], config["num_layers"], config["patch_size"]
        if key in shapes:
            continue
        shapes.add(key)
        set_seed(0)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = make_model(config, "cuda")
        opt, scheduler = build_optimizer(model, config["weight_decay"], 300)
        offsets = np.arange(p.BATCH+1) * 24
        batches = Batches(torch.randn((int(offsets[-1]), p.L, p.WIDTH), dtype=torch.float16),
                          offsets, "lt", "cuda")
        rows = np.arange(p.BATCH)
        labels = torch.arange(p.BATCH, device="cuda") % 2
        # Warm up the optimizer before timing. All trials use the same tensor shape.
        train_batch(model, batches.get(rows), labels, opt, scheduler)
        torch.cuda.synchronize()
        t = time.monotonic()
        for _ in range(4):
            loss = train_batch(model, batches.get(rows), labels, opt, scheduler)
        torch.cuda.synchronize()
        step = (time.monotonic()-t)/4
        require(torch.isfinite(loss).item(), "training failed")
        t = time.monotonic()
        predict(model, batches, [rows]*4)
        torch.cuda.synchronize()
        score = (time.monotonic()-t)/4
        details.append(dict(shape=key, step_s=step, score_s=score,
                            peak_gb=torch.cuda.max_memory_allocated()/1e9))
        print(details[-1], flush=True)
        del opt, scheduler, model, batches
    require(len(details) == 12, "missing shape")
    # Two weight decays per shape, three initialization seeds. Includes every validation epoch.
    seconds = [p.EPOCHS * sum(6*(a*r["step_s"] + b*r["score_s"]) for r in details)
               + c*3*max(r["score_s"] for r in details) for a,b,c in steps]
    record = dict(code=p.signature(), device=torch.cuda.get_device_name(), shapes=details,
                  estimated_compute_hours=sum(seconds)/3600, longest_split_hours=max(seconds)/3600,
                  steps_per_epoch=[train_steps, val_steps], test_batches=test_steps,
                  note="Estimate excludes extraction, startup, queue, checkpointing and filesystem delays.")
    p.save_json(path, record)
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["profile", "fit"])
    parser.add_argument("--cell", choices=p.CELLS)
    parser.add_argument("--seed", type=int, choices=p.depth.SEEDS)
    args = parser.parse_args()
    if args.stage == "profile":
        profile()
    else:
        require(args.cell and args.seed is not None, "choose --cell and --seed")
        fit(args.cell, args.seed)
