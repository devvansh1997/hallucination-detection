"""Paired within-prompt comparison after the complete ACT-ViT(s) sweep."""
import importlib
import json

import numpy as np

search = importlib.import_module("113_actvit_search")
p, require = search.p, search.require
stats = p.depth.s99
BOOT = 3000


def load_fit(cell, seed, man):
    ref = p.checked_reference(cell, seed, man)
    train, valid, test = p.split(man, seed)
    path = p.OUT / cell / str(seed) / "scores.npz"
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        stamp = meta["stamp"]
        require(stamp["code"] == p.signature() and stamp["features"]["revision"] == p.REVISION
                and stamp["features"]["seq"] == man["sha"] and stamp["features"]["cell"] == cell
                and stamp["seed"] == seed and stamp["reference"] == p.inp.sc.SHA(p.depth.part(cell, seed)),
                "fit provenance mismatch")
        require(len(meta["history"]) == 24 and meta["best"] == search.winner(meta["history"])
                and tuple(meta["training_seeds"]) == p.SEEDS, "wrong selected trial")
        for name, rows in (("train", train), ("valid", valid), ("row", test)):
            require(np.array_equal(z[name], rows), "split mismatch: " + name)
        for name in ("prompt_id", "label", "key", "beam"):
            require(np.array_equal(z[name], man[name][test]), "score alignment mismatch")
        risk = z["risk"]
        require(risk.shape == (len(p.SEEDS), len(test)) and np.isfinite(risk).all()
                and np.all((risk >= 0) & (risk <= 1)), "incomplete or invalid probabilities")
    return dict(window=[ref["window"]], all=[ref["all"]], act=risk), test, meta


def draws(scores, labels, pid, weights):
    q, wins, pairs = stats.question_stats(scores, labels, pid)
    ids, correct, _ = stats.top1_stats(scores, labels, pid)
    require(len(q) and np.array_equal(ids, q), "no mixed prompts")
    counts = weights[:, q].astype(np.float64)
    den = counts @ pairs
    require(np.all(den > 0), "no pairs in bootstrap draw")
    return np.stack([(counts @ wins)/den, (counts @ correct)/counts.sum(axis=1)])


def summary(raw):
    out = {}
    for metric_idx, name in enumerate(("within", "mixed_top1")):
        data = {k: 100*v[metric_idx] for k, v in raw.items()}
        for method in ("window", "all"):
            data[method + "_minus_act"] = data[method] - data["act"]
        out[name] = {k: dict(points=float(v[0]), ci95=np.quantile(v[1:], [.025, .975]).tolist())
                     for k, v in data.items()}
    return out


def report():
    # A question keeps the same weight across methods, generators, test splits
    # and initialization seeds. Train once per split, never bootstrap fit seeds.
    tables, rows, weights, settings = {}, [], {}, {}
    for cell in p.CELLS:
        man = p.inp.source(cell)
        n = len(man["known"])
        if cell[1] not in weights:
            rng = np.random.default_rng(20261222 + ord(cell[1]))
            weights[cell[1]] = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n)/n, BOOT)])
        w = weights[cell[1]]
        splits, selected, versions = [], [], set()
        for seed in p.depth.SEEDS:
            scores, te, meta = load_fit(cell, seed, man)
            y, pid = man["label"][te], man["prompt_id"][te]
            stamp = meta["stamp"]
            versions.add(tuple(stamp[k] for k in ("torch", "transformers", "sklearn"))
                         + (stamp["features"]["file"],))
            selected.append(dict(seed=seed, best=meta["history"][meta["best"]],
                                 mixed=int(len(stats.question_stats(scores["window"][0], y, pid)[0]))))
            # Average the three test metrics, never average ACT-ViT scores into an ensemble.
            splits.append({k: np.mean([draws(s, y, pid, w) for s in bank], axis=0)
                           for k, bank in scores.items()})
        require(len(versions) == 1, "different fits or activations within a cell")
        rows.append({k: np.mean([s[k] for s in splits], axis=0) for k in splits[0]})
        tables[cell], settings[cell] = summary(rows[-1]), selected
    tables["overall"] = summary({k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]})
    result = dict(primary="overall.within.window_minus_act", tables=tables, selected=settings,
                  bootstrap=BOOT, units="AUROC percent or difference in points")
    p.save_json(p.OUT / "comparison.json", result)
    lines = ["# LOTUS and ACT-ViT on shared answers", "",
             "ACT-ViT(s) uses the released grid with grouped validation. Scores average over "
             "three training seeds within each of five splits. Positive differences favor LOTUS.",
             "", "The primary comparison is the original nine-block LOTUS within-prompt gap. "
             "Intervals use a paired question bootstrap conditional on the fitted detectors."]
    for metric, title in (("within", "Within-prompt AUROC"), ("mixed_top1", "Accuracy of the first choice on mixed questions")):
        lines += ["", "## " + title, "",
                  "| Setting | ACT-ViT | LOTUS nine | LOTUS all | Nine gap [95%] | All gap [95%] |",
                  "|---|---:|---:|---:|---:|---:|"]
        for cell, table in tables.items():
            label = "Four-setting mean" if cell == "overall" else " / ".join(p.inp.names(cell))
            cells = []
            for k in ("act", "window", "all", "window_minus_act", "all_minus_act"):
                item = table[metric][k]
                cells.append("%.2f" % item["points"] + (" [%.2f, %.2f]" % tuple(item["ci95"])
                                                         if k.endswith("_act") else ""))
            lines.append("| " + " | ".join([label] + cells) + " |")
    (p.OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report()
