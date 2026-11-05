"""What is the decoder reading? Compares the structure of its predictions with each image-model
layer and with raw pixels, so a low-level target can be told apart from a semantic one.

rsa:        Spearman correlation between the query-by-query similarity of the predictions and the
            image-by-image similarity in a reference space (test images only).
error_bias: when the top-1 guess is wrong, how similar the guessed image is to the true one in a
            reference space, as a z-score against all image pairs (0 = no better than random).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr


def similarity_matrix(x: torch.Tensor) -> np.ndarray:
    x = x.float().cpu()
    x = F.normalize(x - x.mean(0, keepdim=True), dim=-1)
    return (x @ x.t()).numpy()


def rsa(pred: torch.Tensor, refs: dict[str, np.ndarray]) -> dict[str, float]:
    iu = np.triu_indices(len(pred), 1)
    s = similarity_matrix(pred)[iu]
    return {n: float(spearmanr(s, r[iu]).statistic) for n, r in refs.items()}


def error_bias(sim: torch.Tensor, refs: dict[str, np.ndarray]) -> dict[str, float]:
    """sim: [n, n] query-by-gallery with query i belonging to gallery item i."""
    guess = sim.argmax(1).numpy()
    wrong = guess != np.arange(len(guess))
    out = {}
    for n, r in refs.items():
        off = r[np.triu_indices(len(r), 1)]
        out[n] = float((r[np.arange(len(r))[wrong], guess[wrong]].mean() - off.mean()) / off.std()) if wrong.any() else float("nan")
    return out


def pixel_vectors(root: str | Path, files: list[str], size: int = 64) -> torch.Tensor:
    x = np.stack([np.asarray(Image.open(Path(root) / f).convert("RGB").resize((size, size)), dtype=np.float32).ravel()
                  for f in files])
    return torch.from_numpy(x)
