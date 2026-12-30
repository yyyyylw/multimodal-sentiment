"""Read the two official manifests in order, directly from the course archive."""
import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from html import unescape
from io import BytesIO
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from PIL import Image

LABELS = ("negative", "neutral", "positive")


def clean(text):
    text = unicodedata.normalize("NFKC", unescape(text))
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", "http", text)
    text = re.sub(r"(?<!\w)@[a-zA-Z0-9_]+", "@user", text)
    return " ".join(text.split())


@dataclass
class Sample:
    guid: str
    tag: str
    text: str
    image_hash: str
    encoding: str


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []
        with ZipFile(path) as z:
            roots = [n[:-len("train.txt")] for n in z.namelist()
                     if n.split("/")[-1] == "train.txt" and "__MACOSX" not in n]
            if len(roots) != 1:
                raise ValueError("Expected one train.txt in project5.zip")
            self.root = roots[0]
            self.base = self.root + "data/"
            self.test_source = z.read(self.root + "test_without_label.txt")
            self._read(z, z.read(self.root + "train.txt"), LABELS)
            self.n_train = len(self.rows)
            self._read(z, self.test_source, ("null",))
            if len({r.guid for r in self.rows}) != len(self.rows):
                raise ValueError("Duplicate guid within or across manifests")
            self.unused = sum(n.startswith(self.base) and n.endswith(".jpg")
                              for n in z.namelist()) - len(self.rows)

    def _read(self, z, manifest, allowed):
        data = csv.reader(manifest.decode("utf-8-sig").splitlines())
        if next(data) != ["guid", "tag"]:
            raise ValueError("Expected guid,tag")
        for guid, tag in data:
            if not guid.isdecimal() or tag not in allowed:
                raise ValueError((guid, tag))
            raw = z.read(self.base + guid + ".txt")
            try:
                text, enc = raw.decode("utf-8"), "utf-8"
            except UnicodeDecodeError:
                text, enc = raw.decode("gb18030"), "gb18030"
            digest = sha256(z.read(self.base + guid + ".jpg")).hexdigest()
            self.rows.append(Sample(guid, tag, clean(text), digest, enc))

    def fingerprint(self):
        h = sha256()
        for r in self.rows:
            h.update(f"{r.guid}\t{r.text}\t{r.image_hash}\n".encode())
        return h.hexdigest()

    def images(self):
        with ZipFile(self.path) as z:
            for r in self.rows:
                with Image.open(BytesIO(z.read(self.base + r.guid + ".jpg"))) as im:
                    yield im.convert("RGB")

    def write_test(self, labels, target):
        # Preserve the exact byte order, header and line endings of the source.
        rows = self.rows[self.n_train:]
        if len(labels) != len(rows) or not set(labels) <= set(LABELS):
            raise ValueError("Invalid number of predictions or unknown tag")
        labels = iter(labels)
        data = re.sub(rb"(?<=,)null(?=\r?$)", lambda _: next(labels).encode(),
                      self.test_source, flags=re.M)
        if [s.split(",")[0] for s in data.decode("utf-8-sig").splitlines()[1:]] != [
                r.guid for r in rows] or b",null" in data:
            raise ValueError("Test output failed order/format check")
        Path(target).write_bytes(data)

    def audit(self):
        train = self.rows[:self.n_train]
        return dict(train=dict(Counter(r.tag for r in train)), test=len(self.rows)-len(train),
                    unused=self.unused, decoding=dict(Counter(r.encoding for r in self.rows)),
                    train_texts=len({r.text.casefold() for r in train}),
                    train_images=len({r.image_hash for r in train}))
