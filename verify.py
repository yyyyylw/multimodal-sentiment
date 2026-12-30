"""Independently check saved predictions, split integrity and reported metrics."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from dataset import Dataset, LABELS
from splits import split, SEED


def check(value, msg):
    if not value:
        raise ValueError(msg)


def verify(ds, out):
    y, group, tr, va, inner = split(ds)
    a, b = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    overlap = np.isin(group[b], group[a]).sum()
    heldout_overlap = np.isin(group[va], group[tr]).sum()
    check(heldout_overlap == 0, "Group leakage")
    audit = dict(random_overlap=int(overlap), grouped_overlap=int(heldout_overlap),
                 n_groups=int(len(set(group))), validation_groups=int(len(set(group[va]))),
                 repeated_groups=int((np.bincount(group) > 1).sum()),
                 conflicting_groups=sum(len(set(y[group == i])) > 1 for i in set(group)))
    with (out / "split.csv").open(encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    check([r["guid"] for r in split_rows] == [r.guid for r in ds.rows[:ds.n_train]], "Train order")
    check([int(r["group"]) for r in split_rows] == group.tolist(), "Group mismatch")
    for i, (_, held) in enumerate(inner, start=1):
        check(all(split_rows[j]["inner_fold"] == str(i) for j in held), "Inner split mismatch")
    check(all(split_rows[j]["inner_fold"] == "validation" for j in va), "Outer split mismatch")
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    with (out / "validation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check([r["guid"] for r in rows] == [ds.rows[i].guid for i in va], "Validation order")
    truth = [ds.rows[i].tag for i in va]
    check([r["truth"] for r in rows] == truth, "Validation labels")
    for name, row in report["scores"].items():
        pred = [r[name] for r in rows]
        check(set(pred) <= set(LABELS), name + " tags")
        check(np.isclose(accuracy_score(truth, pred), row["accuracy"]), name + " accuracy")
        check(np.isclose(f1_score(truth, pred, average="macro"), row["macro_f1"]), name + " F1")
        check(confusion_matrix(truth, pred, labels=list(LABELS)).tolist() == row["confusion"],
              name + " confusion matrix")
    test = (out / "test_without_label.txt").read_bytes()
    back = re.sub(rb",(positive|neutral|negative)(?=\r?$)", b",null", test, flags=re.M)
    check(b"null" not in test and back == ds.test_source, "Test bytes or order changed")
    check(len(test.splitlines()) == len(ds.rows) - len(y) + 1, "Test size")
    print("All checks passed:", audit)
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="project5.zip")
    p.add_argument("--output", default="results", type=Path)
    args = p.parse_args()
    verify(Dataset(args.data), args.output)
