"""Intermediate ViT-H-14 layers (CLS token and patch mean) for all images, as unit vectors (run once).

Output: data/cache/clip_layers/{dataset}/L{n}_{cls|mean}.npy  [16740, 1280] float16.

Usage:
    python -m src.features.clip_layers --dataset things_eeg2

Paper: Section 3.3. Layer L is the output of transformer block L, counted from 1.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.features.clip_extract import read_index
from src.utils import ROOT, load_config, log

LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]


def main() -> None:
    import open_clip

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="things_eeg2", choices=["things_eeg2", "alljoined"])
    ap.add_argument("--batch_size", type=int, default=64)
    a = ap.parse_args()
    mcfg = load_config("configs/model.yaml")["clip"]
    model, _, preprocess = open_clip.create_model_and_transforms(mcfg["model"], pretrained=mcfg["pretrained"])
    model = model.to("cuda").eval().half()
    blocks = model.visual.transformer.resblocks
    store = {}

    def hook(name):
        def f(_m, _i, o):
            store[name] = o[0] if isinstance(o, tuple) else o
        return f

    for L in LAYERS:
        blocks[L - 1].register_forward_hook(hook(L))
    root, imgs = read_index(a.dataset)
    out_dir = ROOT / "data" / "cache" / "clip_layers" / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    D = model.visual.transformer.width
    out = {(L, p): np.lib.format.open_memmap(out_dir / f"L{L}_{p}.npy", "w+", np.float16, (len(imgs), D))
           for L in LAYERS for p in ("cls", "mean")}
    t0 = time.time()
    load = lambda r: preprocess(Image.open(root / r["file"]).convert("RGB"))
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for s in range(0, len(imgs), a.batch_size):
            batch = torch.stack(list(ex.map(load, imgs[s:s + a.batch_size]))).to("cuda").half()
            model.encode_image(batch)
            for L in LAYERS:
                h = store[L]
                if h.shape[0] != len(batch):          # [L, N, D] layout
                    h = h.permute(1, 0, 2)
                h = h.float()
                out[L, "cls"][s:s + len(batch)] = F.normalize(h[:, 0], dim=-1).cpu().numpy()
                out[L, "mean"][s:s + len(batch)] = F.normalize(h[:, 1:].mean(1), dim=-1).cpu().numpy()
            if (s // a.batch_size) % 25 == 0:
                log(f"{s + len(batch)}/{len(imgs)} [{time.time() - t0:.0f}s]")
    for x in out.values():
        x.flush()


if __name__ == "__main__":
    main()
