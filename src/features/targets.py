"""Training targets for the encoder: the final CLIP output or intermediate ViT-H-14 layers.

Names: "final", or layers joined by "+", e.g. "L12_mean+L16_mean~c". "~c" centres each layer on the
mean of the training images, which is computed without touching the test images. Each layer is then
normalised, the layers are concatenated, and the result is normalised.

Paper: Section 3.3 (the old and new targets).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.unified import N_TRAIN_IMAGES
from src.features.clip_extract import load_clip
from src.utils import ROOT


def load_layer(name: str, layer_dir: str | Path, device="cpu") -> torch.Tensor:
    p = Path(layer_dir)
    p = p if p.is_absolute() else ROOT / p
    return torch.from_numpy(np.load(p / f"{name}.npy").astype(np.float32)).to(device)


def load_target(name: str, dataset: str, layer_dir: str | Path, clip_dir: str | Path | None = None, device="cpu") -> torch.Tensor:
    """[N_images, D] unit vectors on the CPU."""
    if name == "final":
        return torch.from_numpy(load_clip(dataset, clip_dir)).float()
    base, _, post = name.partition("~")
    if post not in ("", "c"):
        raise ValueError(f"unknown target suffix {post!r}")
    parts = []
    for b in base.split("+"):
        x = load_layer(b, layer_dir, device)
        if post == "c":
            x = x - x[:N_TRAIN_IMAGES].mean(0, keepdim=True)
        parts.append(F.normalize(x, dim=-1))
    return F.normalize(torch.cat(parts, 1), dim=-1).cpu()
