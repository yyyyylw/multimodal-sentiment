"""Cache only label-independent outputs of two frozen encoders."""
import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from dataset import Dataset, LABELS

CLIP = ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
TWEET = ("cardiffnlp/twitter-roberta-base-sentiment-latest",
         "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7")
REVISION = f"v1:{CLIP[1]}:{TWEET[1]}"


def model_path(pair, local_root):
    repo, revision = pair
    if local_root:
        return str(Path(local_root) / repo.split("/")[-1])
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, revision=revision, allow_patterns=[
        "config.json", "pytorch_model.bin", "tokenizer*.json", "vocab.json",
        "special_tokens_map.json", "merges.txt", "preprocessor_config.json"])


def encode_text(texts, tok, forward, length, batch):
    import torch
    # Sorting reduces padding. Restore the manifest order before saving.
    idx = np.argsort([len(t) for t in texts], kind="stable")
    chunks = []
    start = perf_counter()
    for i in range(0, len(idx), batch):
        t = [texts[j] for j in idx[i:i+batch]]
        inputs = tok(t, padding=True, truncation=True, max_length=length,
                     return_tensors="pt")
        chunks.append(forward(inputs).cpu())
        if i % (batch * 25) == 0:
            print(f"text {i+len(t)}/{len(idx)}, {perf_counter()-start:.1f}s", flush=True)
    return torch.cat(chunks).numpy()[np.argsort(idx)]


def clip_features(ds, opt):
    import torch
    from torchvision import transforms as T
    from transformers import CLIPModel, CLIPTokenizer

    path = model_path(CLIP, opt.weights)
    m = CLIPModel.from_pretrained(path, local_files_only=True).eval()
    tok = CLIPTokenizer.from_pretrained(path, local_files_only=True)
    prep = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
        T.ToTensor(), T.Normalize((0.48145466, 0.4578275, 0.40821073),
                                  (0.26862954, 0.26130258, 0.27577711))])
    images = ds.images()
    chunks = []
    start = perf_counter()
    with torch.inference_mode():
        while batch := list(islice(images, opt.batch)):
            pixels = torch.stack([prep(im) for im in batch])
            hidden = m.vision_model(pixel_values=pixels).pooler_output
            chunks.append(m.visual_projection(hidden).cpu())
            if len(chunks) % 10 == 1:
                n = (len(chunks)-1) * opt.batch + len(batch)
                print(f"image {n}/{len(ds.rows)}, {perf_counter()-start:.1f}s", flush=True)
        image = torch.cat(chunks).numpy()
        text = encode_text([r.text for r in ds.rows], tok, lambda x:
                           m.text_projection(m.text_model(**x).pooler_output), 77, opt.batch)
    return dict(image=image, clip=text)


def tweet_features(ds, opt):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = model_path(TWEET, opt.weights)
    m = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tuple(m.config.id2label[i].lower() for i in range(3)) != LABELS:
        raise ValueError("Check the order of sentiment labels")

    def forward(inputs):
        h = m.roberta(**inputs).last_hidden_state
        return torch.cat((h[:, 0, :], m.classifier(h).softmax(dim=1)), dim=1)

    with torch.inference_mode():
        x = encode_text([r.text for r in ds.rows], tok, forward, 128, opt.batch)
    return dict(tweet=x[:, :-3], prior=x[:, -3:])


def load_features(ds, cache):
    out = {}
    for name in ["clip", "tweet"]:
        with np.load(Path(cache) / (name + ".npz"), allow_pickle=False) as z:
            if str(z["fingerprint"]) != ds.fingerprint() or str(z["version"]) != REVISION:
                raise ValueError("Data or model changed. Run features.py --force.")
            for field in z.files:
                if field not in {"fingerprint", "version"}:
                    out[field] = z[field]
                    if len(out[field]) != len(ds.rows) or not np.isfinite(out[field]).all():
                        raise ValueError(field)
    return out


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--data", default="project5.zip")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--weights", help="Directory containing the two optional local models")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--force", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(opt.threads)
    torch.manual_seed(408)
    opt.cache.mkdir(exist_ok=True, parents=True)
    ds = Dataset(opt.data)
    print(ds.audit(), flush=True)
    for name, func in [("clip", clip_features), ("tweet", tweet_features)]:
        file = opt.cache / (name + ".npz")
        if file.exists() and not opt.force:
            continue
        x = func(ds, opt)
        np.savez(file, **x, fingerprint=ds.fingerprint(), version=REVISION)
    print({k: v.shape for k, v in load_features(ds, opt.cache).items()})


if __name__ == "__main__":
    main()
