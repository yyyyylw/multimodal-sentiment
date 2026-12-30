"""L2-regularised classifiers, out-of-fold tuning and logit-level fusion."""
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import normalize

CS = (0.25, 1.0, 4.0, 16.0)
WEIGHTS = tuple(i/10 for i in range(1, 10))
GAMMAS = (0., 0.15, 0.30, 0.45, 0.60, 0.75, 0.90)
BRANCHES = ("text", "image")


def build_inputs(x, captions, train, target):
    """All learned transforms are fit on the current training fold only."""
    idx = np.r_[train, target]

    def centered(key):
        a = x[key].astype(np.float64, copy=False)
        return normalize(a[idx] - a[train].mean(axis=0))

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)#?\b\w\w+\b|[!?]+",
                                 ngram_range=(1, 2), min_df=2, max_features=6000,
                                 sublinear_tf=True)
    vectorizer.fit(captions[train])
    lexical = vectorizer.transform(captions[idx])
    semantic = np.column_stack((centered("clip"), centered("tweet"), x["prior"][idx]))
    text = hstack((csr_matrix(semantic), lexical), format="csr")
    return {"text": text, "image": centered("image")}


def scores(features, y, c):
    """Rows after len(y) are a prediction batch, never included in fit."""
    head = LogisticRegression(C=c, solver="lbfgs", max_iter=500, tol=1e-5)
    head.fit(features[:len(y)], y)
    return head.decision_function(features[len(y):])


def prior(y):
    return np.log(np.bincount(y, minlength=3) / len(y))


def fuse(text, image, log_prior, w, gamma):
    logits = (1 - w) * text + w * image
    return logits - gamma * log_prior


def metrics(y, pred):
    cm = np.bincount(3*y + pred, minlength=9).reshape(3, 3)
    tp = cm.diagonal()
    actual, guessed = cm.sum(axis=1), cm.sum(axis=0)
    f1 = 2*tp / np.maximum(actual + guessed, 1)
    return dict(accuracy=float(tp.sum() / len(y)), macro_f1=float(f1.mean()),
                f1=f1.tolist(), recall=(tp / np.maximum(actual, 1)).tolist(),
                precision=(tp / np.maximum(guessed, 1)).tolist(),
                confusion=cm.tolist())


def objective(row):
    return (row["accuracy"] + row["macro_f1"]) / 2


def best(rows):
    # Resolve ties by higher accuracy and then by weaker prior correction.
    return max(rows, key=lambda r: (objective(r), r["accuracy"], -r["gamma"]))


def tune(x, captions, y, tr, inner):
    """Pool every inner held-out prediction once. No outer validation labels."""
    oof = {k: {c: np.full((len(y), 3), np.nan) for c in CS} for k in BRANCHES}
    lp = np.full((len(y), 3), np.nan)
    counts = np.zeros(len(y), dtype=int)
    for i, (a, b) in enumerate(inner, start=1):
        print(f"Inner fold {i}/{len(inner)}", flush=True)
        counts[b] += 1
        lp[b] = prior(y[a])
        inputs = build_inputs(x, captions, a, b)
        for k, c in product(BRANCHES, CS):
            oof[k][c][b] = scores(inputs[k], y[a], c)
    if not np.all(counts[tr] == 1) or counts.sum() != len(tr):
        raise ValueError("Expected exactly one held-out prediction per training example")

    losses, selected, logits = {}, {}, {}
    for k in BRANCHES:
        losses[k] = {c: float(log_loss(y[tr], softmax(oof[k][c][tr], axis=1))) for c in CS}
        selected[k] = min(losses[k], key=losses[k].get)
        logits[k] = oof[k][selected[k]][tr]

    grid = []
    for w, gamma in product((0., *WEIGHTS, 1.), GAMMAS):
        z = fuse(logits["text"], logits["image"], lp[tr], w, gamma)
        row = metrics(y[tr], z.argmax(axis=1))
        grid.append(dict(w=w, gamma=gamma, accuracy=row["accuracy"], macro_f1=row["macro_f1"],
                         mean=objective(row)))
    joint = best(r for r in grid if 0 < r["w"] < 1)
    choices = {"joint": joint, "text": best(r for r in grid if r["w"] == 0),
               "image": best(r for r in grid if r["w"] == 1)}
    return dict(c=selected, log_loss=losses, settings=choices, grid=grid)


def infer(x, captions, y, tr, target, config):
    feats = build_inputs(x, captions, tr, target)
    return tuple(scores(feats[k], y[tr], config["c"][k]) for k in BRANCHES)
