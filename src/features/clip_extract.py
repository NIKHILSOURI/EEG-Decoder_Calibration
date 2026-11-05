"""CLIP image embeddings for every image of a dataset (run once).

Output: data/cache/clip/{dataset}.npy  [16740, D] float16, L2-normalised, row = global image idx.

Usage:
    python -m src.features.clip_extract --dataset things_eeg2 [--device cuda]
    python -m src.features.clip_extract --dataset alljoined   # reuses things_eeg2 if images match
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.utils import ROOT, load_config, log


def read_index(dataset: str) -> tuple[Path, list[dict]]:
    cfg = load_config(f"configs/{dataset}.yaml")["dataset"]
    with open(ROOT / cfg["cache_dir"] / "images.json") as f:
        d = json.load(f)
    return Path(d["root"]), d["images"]


def image_digest(path: Path) -> str:
    """Hash of the decoded pixels at 64x64, so identical images match whatever their file name."""
    with Image.open(path) as im:
        return hashlib.md5(np.asarray(im.convert("RGB").resize((64, 64))).tobytes()).hexdigest()


def same_images(a: str, b: str, n: int = 300, seed: int = 0) -> bool:
    ra, ia = read_index(a)
    rb, ib = read_index(b)
    if len(ia) != len(ib):
        return False
    idx = np.random.default_rng(seed).choice(len(ia), size=min(n, len(ia)), replace=False)
    bad = sum(image_digest(ra / ia[i]["file"]) != image_digest(rb / ib[i]["file"]) for i in idx)
    log(f"image check {a} vs {b}: {n - bad}/{n} identical")
    return bad == 0


@torch.no_grad()
def extract(dataset: str, device: str, limit: int | None = None, model_name: str | None = None,
            pretrained: str | None = "config") -> np.ndarray:
    import open_clip

    mcfg = load_config("configs/model.yaml")["clip"]
    model_name = model_name or mcfg["model"]
    pretrained = mcfg["pretrained"] if pretrained == "config" else pretrained
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(device).eval()
    if device.startswith("cuda"):
        model = model.half()
    root, imgs = read_index(dataset)
    imgs = imgs[:limit] if limit else imgs
    out = np.zeros((len(imgs), model.visual.output_dim), dtype=np.float32)
    bs = mcfg["batch_size"]
    for s in range(0, len(imgs), bs):
        batch = torch.stack([preprocess(Image.open(root / r["file"]).convert("RGB")) for r in imgs[s:s + bs]])
        batch = batch.to(device, dtype=next(model.parameters()).dtype)
        f = model.encode_image(batch).float()
        out[s:s + len(batch)] = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
        if (s // bs) % 50 == 0:
            log(f"{dataset}: {s + len(batch)}/{len(imgs)}")
    return out


def cache_path(dataset: str, cache_dir: str | Path | None = None) -> Path:
    d = Path(cache_dir) if cache_dir else Path(load_config("configs/model.yaml")["clip"]["cache_dir"])
    return (d if d.is_absolute() else ROOT / d) / f"{dataset}.npy"


def load_clip(dataset: str, cache_dir: str | Path | None = None) -> np.ndarray:
    x = np.load(cache_path(dataset, cache_dir)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["things_eeg2", "alljoined"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="only first N images (testing)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None, help="override the config model (testing)")
    ap.add_argument("--no_pretrained", action="store_true", help="random weights, no download (testing)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else cache_path(a.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.dataset == "alljoined" and a.limit is None and cache_path("things_eeg2").exists() \
            and same_images("things_eeg2", "alljoined"):
        shutil.copyfile(cache_path("things_eeg2"), out)
        log("alljoined uses the THINGS-EEG2 images; copied the cache")
        return
    feats = extract(a.dataset, a.device, a.limit, a.model, None if a.no_pretrained else "config")
    np.save(out, feats.astype(np.float16))
    norms = np.linalg.norm(feats, axis=1)
    log(f"saved {out} {feats.shape}; norms {norms.min():.4f}-{norms.max():.4f}")


if __name__ == "__main__":
    main()
