"""B2: encoder trained on other subjects, cosine retrieval, no labels from the new person."""
from __future__ import annotations

import torch

from src.eval.retrieval import similarity


def zero_shot(q_e: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    return similarity(q_e, gallery)
