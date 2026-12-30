"""Run the fixed split, tune, evaluate once and refit for test predictions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from dataset import Dataset, LABELS
from features import load_features
from model import fuse, infer, metrics, prior, tune
from splits import SEED, split


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def breakdown(y, t, f, mask):
    before, after = t[mask] == y[mask], f[mask] == y[mask]
    return dict(n=int(mask.sum()), text_ok=int(before.sum()), fusion_ok=int(after.sum()),
                fixed=int((~before & after).sum()), lost=int((before & ~after).sum()))


def bootstrap(y, t, f, groups, rng, repeats=2000):
    """Paired differences. Resample whole held-out groups, not individual posts."""
    _, ids = np.unique(groups, return_inverse=True)
    buckets = [np.flatnonzero(ids == i) for i in range(ids.max()+1)]
    deltas = []
    for _ in range(repeats):
        draw = rng.integers(len(buckets), size=len(buckets))
        j = np.concatenate([buckets[i] for i in draw])
        vf, vt = metrics(y[j], f[j]), metrics(y[j], t[j])
        deltas.append([vf[k]-vt[k] for k in ("accuracy", "macro_f1")])
    low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
    return dict(repeats=repeats, accuracy=[low[0], high[0]], macro_f1=[low[1], high[1]])


def evaluate(y, groups, lp, text, image, config):
    settings = config["settings"]
    w, gamma = settings["joint"]["w"], settings["joint"]["gamma"]
    variants = {
        "text": (0., gamma), "image": (1., gamma), "equal": (0.5, gamma),
        "uncorrected": (w, 0.), "fusion": (w, gamma),
        "text_tuned": (0., settings["text"]["gamma"]),
        "image_tuned": (1., settings["image"]["gamma"]),
    }
    preds = {"majority": np.full_like(y, lp.argmax())}
    for key, (weight, adjustment) in variants.items():
        preds[key] = fuse(text, image, lp, weight, adjustment).argmax(axis=1)
    summary = {k: metrics(y, v) for k, v in preds.items()}

    rng = np.random.default_rng(SEED)
    shuffled = []
    for _ in range(200):
        shuffled_image = image[rng.permutation(len(y))]
        pred = fuse(text, shuffled_image, lp, w, gamma).argmax(axis=1)
        row = metrics(y, pred)
        shuffled.append([row["accuracy"], row["macro_f1"]])
    perm = dict(repeats=len(shuffled))
    for j, name in enumerate(["accuracy", "macro_f1"]):
        a = np.array(shuffled)[:, j]
        perm[name] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)),
                          q025=float(np.quantile(a, .025)), q975=float(np.quantile(a, .975)))

    t, f = preds["text"], preds["fusion"]
    p = np.sort(softmax(fuse(text, image, lp, 0., gamma), axis=1), axis=1)
    gap = p[:, -1] - p[:, -2]
    low = gap < 0.20
    effects = {name: breakdown(y, t, f, mask) for name, mask in
               [("all", np.ones(len(y), bool)), ("gap_below_0.20", low), ("gap_at_least_0.20", ~low)]}
    ci = bootstrap(y, t, f, groups, rng)
    return preds, gap, dict(scores=summary, shuffle=perm, changes=effects, bootstrap=ci)


def run(opt):
    out = opt.output
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset(opt.data)
    x = load_features(ds, opt.cache)
    captions = np.array([r.text for r in ds.rows])
    y, groups, tr, va, inner = split(ds)
    info = dict(seed=SEED, data=ds.audit(), labels=LABELS, groups=len(set(groups)),
                train=np.bincount(y[tr]).tolist(), validation=np.bincount(y[va]).tolist())
    print(info, flush=True)
    fold_map = {int(j): str(i) for i, (_, b) in enumerate(inner, 1) for j in b}
    write_csv(out / "split.csv", [
        dict(guid=ds.rows[j].guid, group=int(groups[j]), inner_fold=fold_map.get(j, "validation"))
        for j in range(len(y))])

    config = tune(x, captions, y, tr, inner)
    write_csv(out / "search.csv", config.pop("grid"))
    print("Selected", config, flush=True)
    text, image = infer(x, captions, y, tr, va, config)
    preds, margin, diag = evaluate(y[va], groups[va], prior(y[tr]), text, image, config)
    write_csv(out / "validation.csv", [
        dict(guid=ds.rows[j].guid, truth=LABELS[y[j]], text_gap=float(margin[i]),
             **{k: LABELS[v[i]] for k, v in preds.items()}) for i, j in enumerate(va)])
    for k, v in diag["scores"].items():
        print(f"{k:14s} Accuracy={v['accuracy']:.4%}  Macro-F1={v['macro_f1']:.4%}", flush=True)

    # Keep every chosen parameter fixed when retraining on the full labelled set.
    train = np.arange(ds.n_train)
    test = np.arange(ds.n_train, len(ds.rows))
    text, image = infer(x, captions, y, train, test, config)
    choice = config["settings"]["joint"]
    pred = fuse(text, image, prior(y), choice["w"], choice["gamma"]).argmax(axis=1)
    tags = [LABELS[i] for i in pred]
    ds.write_test(tags, out / "test_without_label.txt")
    report = dict(**info, tuning=config, **diag, test_prediction_counts=dict(Counter(tags)))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print("Test predictions", len(tags), report["test_prediction_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="project5.zip")
    parser.add_argument("--cache", default="cache", type=Path)
    parser.add_argument("--output", default="results", type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args())
