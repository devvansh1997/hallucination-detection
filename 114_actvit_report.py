"""Paired within-prompt comparison after the complete ACT-ViT(s) sweep."""
import argparse
import importlib
import json

import numpy as np

search = importlib.import_module("113_actvit_search")
p, require = search.p, search.require
stats = p.depth.s99
BOOT = 3000


lotus = importlib.import_module("115_actvit_lotus")
LOTUS = {"window": "Original nine", "all": "Original all",
         "fit_window": "Fit only, nine", "fit_all": "Fit only, all",
         "matched_window": "Matched, nine", "matched_all": "Matched, all"}


def check_rows(z, man, train, valid, test):
    for name, rows in (("train", train), ("valid", valid), ("row", test)):
        require(np.array_equal(z[name], rows), "split mismatch: " + name)
    for name in ("prompt_id", "label", "key", "beam"):
        require(np.array_equal(z[name], man[name][test]), "score alignment mismatch: " + name)


def load_fit(cell, seed, man):
    ref = p.checked_reference(cell, seed, man)
    train, valid, test = p.split(man, seed)
    folder = p.OUT / cell / str(seed)
    scores = {d: [ref[d]] for d in p.depth.DEPTHS}
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        stamp = meta["stamp"]
        p.check_features(stamp["features"], cell, man)
        require(stamp["code"] == p.signature() == stamp["features"]["code"]
                and stamp["seed"] == seed
                and stamp["reference"] == p.inp.sc.SHA(p.depth.part(cell, seed, p.ref_root(cell))),
                "fit provenance mismatch")
        require(len(meta["history"]) == 24 and meta["best"] == search.winners(meta["history"])
                and tuple(meta["training_seeds"]) == p.SEEDS, "wrong selected trials")
        check_rows(z, man, train, valid, test)
        for name in search.CRITERIA:
            risk = z["risk_" + name]
            require(risk.shape == (len(p.SEEDS), len(test)) and np.all((risk >= 0) & (risk <= 1)),
                    "incomplete or invalid ACT probabilities")
            scores["act_" + name] = risk
    with np.load(folder / "controls.npz", allow_pickle=False) as z:
        control = json.loads(str(z["meta"]))
        require(all(control[k] == stamp[k] for k in ("code", "seed", "reference", "features"))
                and control["inputs"] == lotus.original_inputs(cell, seed), "unmatched LOTUS sources")
        check_rows(z, man, train, valid, test)
        for span in lotus.SPANS:
            for d in p.depth.DEPTHS:
                k = span + "_" + d
                risk = z[k]
                require(risk.shape == test.shape and np.all((risk >= 0) & (risk <= 1)),
                        "invalid LOTUS control")
                scores[k] = [risk]
    return scores, test, meta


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
        for method in LOTUS:
            for rule in search.CRITERIA:
                data[method + "_minus_act_" + rule] = data[method] - data["act_" + rule]
        data["act_within_minus_act_pooled"] = data["act_within"] - data["act_pooled"]
        for d in p.depth.DEPTHS:
            data["fit_minus_original_" + d] = data["fit_" + d] - data[d]
            data["matched_minus_fit_" + d] = data["matched_" + d] - data["fit_" + d]
        out[name] = {k: dict(points=float(v[0]), ci95=np.quantile(v[1:], [.025, .975]).tolist())
                     for k, v in data.items()}
    return out


def report(cells=p.CELLS, tag="all"):
    # A question keeps the same weight across methods, generators, test splits
    # and initialization seeds. Train once per split, never bootstrap fit seeds.
    tables, rows, weights, settings = {}, [], {}, {}
    for cell in cells:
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
                         + (stamp["features"]["file"], stamp["features"]["matched"]))
            selected.append(dict(seed=seed, best={k: meta["history"][i] for k, i in meta["best"].items()},
                                 mixed=int(len(stats.question_stats(scores["window"][0], y, pid)[0]))))
            # Average the three test metrics, never average ACT-ViT scores into an ensemble.
            splits.append({k: np.mean([draws(s, y, pid, w) for s in bank], axis=0)
                           for k, bank in scores.items()})
        require(len(versions) == 1, "different fits or activations within a cell")
        rows.append({k: np.mean([s[k] for s in splits], axis=0) for k in splits[0]})
        tables[cell], settings[cell] = summary(rows[-1]), selected
    tables["overall"] = summary({k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]})
    result = dict(primary="overall.within.window_minus_act_pooled",
                  matched="overall.within.matched_window_minus_act_within",
                  tables=tables, selected=settings, bootstrap=BOOT, units="percent or percentage points")
    out_json = p.OUT / ("comparison.json" if tag == "all" else "comparison_%s.json" % tag)
    out_md = out_json.with_suffix(".md")
    p.save_json(out_json, result)
    lines = ["# LOTUS and ACT-ViT on shared answers (%s)" % tag, "",
             "Both ACT-ViT(s) columns use the same released grid. The column names identify the "
             "validation criterion. Each score averages three initialization metrics within each of "
             "five question splits. All %d settings have equal weight in the mean." % len(cells), "",
             "Original LOTUS uses the entire outer training set. Fit only uses ACT's fitting questions. "
             "Matched also uses the identical answer token span, excluding the final token. "
             "Nine and all refer to block coverage.", "",
             "The primary comparison is original nine-block LOTUS against pooled-selected ACT-ViT "
             "on within-prompt AUROC. The matched comparison uses nine blocks and within-selected "
             "ACT-ViT. Positive gaps favor LOTUS. Intervals use 3,000 paired question resamples "
             "conditional on the fitted detectors. This is an exploratory adaptation."]
    for metric, title in (("within", "Within-prompt AUROC"),
                          ("mixed_top1", "Accuracy of the first choice on mixed questions")):
        lines += ["", "## " + title]
        for cell in ["overall", *cells]:
            label = "%d-setting mean" % len(cells) if cell == "overall" else " / ".join(p.inp.names(cell))
            items = tables[cell][metric]
            lines += ["", "### " + label, "",
                      "ACT-ViT selected by pooled validation scored %.2f. "
                      "ACT-ViT selected by within-prompt validation scored %.2f." %
                      (items["act_pooled"]["points"], items["act_within"]["points"]), "",
                      "| LOTUS | Score | Gap vs pooled selection [95%] | Gap vs within selection [95%] |",
                      "|---|---:|---:|---:|"]
            for key, description in LOTUS.items():
                fields = [description, "%.2f" % items[key]["points"]]
                for rule in search.CRITERIA:
                    item = items[key + "_minus_act_" + rule]
                    fields.append("%.2f [%.2f, %.2f]" % (item["points"], *item["ci95"]))
                lines.append("| " + " | ".join(fields) + " |")
    out_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=list(p.CELLS), choices=p.CELLS)
    parser.add_argument("--tag", default="all")
    args = parser.parse_args()
    report(args.cells, args.tag)
