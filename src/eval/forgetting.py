"""Forgetting (E4): accuracy on previously learned subjects before and after adapting
to a new one. Old subjects are evaluated on their test images (never trained on)."""
from __future__ import annotations

import torch

from src.eval.retrieval import similarity, topk_accuracy
from src.models.eeg_encoder import encode_array


@torch.no_grad()
def zero_shot_on(enc, old_tests: list[tuple[int, object, torch.Tensor]], device) -> dict:
    """old_tests: (subject, normalised test EEG [200, C, T], gallery [200, D])."""
    out = {}
    for sub, x, gal in old_tests:
        e = encode_array(enc, x, device)
        out[sub] = topk_accuracy(e, gal, range(len(gal)))["top1"]
    return out
