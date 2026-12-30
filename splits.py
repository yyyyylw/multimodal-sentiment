"""Group related posts before splitting to avoid leakage across folds."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from dataset import LABELS

SEED = 408


def make_groups(rows):
    """Transitive closure: same normalised caption OR exact same JPEG bytes."""
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in [("caption", row.text.casefold()), ("image", row.image_hash)]:
            if key[1]:
                j = seen.setdefault(key, i)
                parent[root(i)] = root(j)
    return np.array([root(i) for i in range(len(rows))])


def folds(indices, y, groups, count, seed):
    cv = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    for a, b in cv.split(indices, y[indices], groups=groups[indices]):
        train, val = indices[a], indices[b]
        if set(groups[train]) & set(groups[val]):
            raise AssertionError("A duplicate group crossed the split")
        yield train, val


def split(ds):
    rows = ds.rows[:ds.n_train]
    y = np.array([LABELS.index(r.tag) for r in rows])
    groups = make_groups(rows)
    # The first fold is fixed in advance and never used to select a setting.
    train, val = next(folds(np.arange(len(y)), y, groups, 5, SEED))
    inner = list(folds(train, y, groups, 4, SEED+1))
    return y, groups, train, val, inner


if __name__ == "__main__":
    import sys
    from dataset import Dataset
    ds = Dataset(sys.argv[1])
    y, g, tr, va, inner = split(ds)
    print(ds.audit())
    print("groups", len(set(g)), "largest", np.bincount(g).max())
    for name, part in [("train", tr), ("validation", va)]:
        print(name, len(part), np.bincount(y[part]))
    print("inner", [np.bincount(y[b]).tolist() for a, b in inner])
    for key in (lambda r: r.text.casefold(), lambda r: r.image_hash):
        print("overlap", len({key(ds.rows[i]) for i in tr} & {key(ds.rows[i]) for i in va}))
