"""Small local tests. No network, model weights or course archive required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from dataset import Dataset, Sample, clean
from splits import make_groups, folds
from model import fuse, metrics, build_inputs


class PipelineTests(unittest.TestCase):
    def test_cleaning(self):
        self.assertEqual(clean("  @Demo   #Happy! https://t.co/xx "), "@user #Happy! http")
        self.assertEqual(clean("&amp; #Joy"), "& #Joy")

    def test_manifest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with ZipFile(path / "tiny.zip", "w") as z:
                z.writestr("train.txt", "guid,tag\n1,neutral\n")
                z.writestr("test_without_label.txt", b"guid,tag\r\n3,null\r\n2,null")
                for i in [1, 2, 3, 4]:
                    z.writestr(f"data/{i}.txt", "数据…".encode("gb18030"))
                    z.writestr(f"data/{i}.jpg", bytes([i]))
            ds = Dataset(path / "tiny.zip")
            self.assertEqual([r.guid for r in ds.rows], ["1", "3", "2"])
            self.assertEqual(ds.rows[0].text, "数据...")
            out = path / "labels.txt"
            ds.write_test(["negative", "neutral"], out)
            self.assertEqual(out.read_bytes(), b"guid,tag\r\n3,negative\r\n2,neutral")
            with self.assertRaises(ValueError):
                ds.write_test(["neutral", "null"], out)

    def test_transitive_duplicates(self):
        rows = [Sample(str(i), "positive", s, pic, "utf-8") for i, (s, pic)
                in enumerate([("A", "a"), ("a", "b"), ("B", "b"), ("C", "c")])]
        g = make_groups(rows)
        self.assertTrue(g[0] == g[1] == g[2] != g[3])
        y = np.arange(90) % 3
        groups = np.arange(90) // 2
        for a, b in folds(np.arange(90), y, groups, 3, 408):
            self.assertFalse(set(groups[a]) & set(groups[b]))

    def test_no_validation_fit(self):
        rng = np.random.default_rng(0)
        x = {k: rng.normal(size=(6, 3)) for k in ("clip", "tweet", "prior", "image")}
        texts = np.array(["#joy today", "#joy again", "hi", "hello", "hi", "hi"])
        tr, va = np.arange(4), np.arange(4, 6)
        base = build_inputs(x, texts, tr, va)
        texts[va] = "changed"
        for v in x.values():
            v[va] += 100
        new = build_inputs(x, texts, tr, va)
        np.testing.assert_allclose(base["image"][tr], new["image"][tr])
        np.testing.assert_allclose(base["text"][tr].toarray(), new["text"][tr].toarray())

    def test_ablation_and_metrics(self):
        a, b = np.eye(3), np.eye(3)[::-1]
        lp = np.log([.2, .3, .5])
        np.testing.assert_allclose(fuse(a, b, lp, 0., 0.), a)
        np.testing.assert_allclose(fuse(a, b, lp, 1., 0.), b)
        y, pred = np.array([0, 1, 1, 1, 2]), np.array([2, 1, 0, 1, 2])
        row = metrics(y, pred)
        self.assertAlmostEqual(row["macro_f1"], f1_score(y, pred, average="macro"))
        self.assertAlmostEqual(row["accuracy"], accuracy_score(y, pred))


if __name__ == "__main__":
    unittest.main()
