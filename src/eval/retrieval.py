"""200-way zero-shot retrieval against the CLIP vectors of the unseen test images."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def similarity(pred: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    return F.normalize(pred.float(), dim=-1) @ F.normalize(gallery.float(), dim=-1).t()


def ranks_from_sim(sim: torch.Tensor, true_idx) -> np.ndarray:
    """0-based rank of the true gallery item for each query (ties count against us)."""
    true_idx = torch.as_tensor(np.asarray(true_idx), dtype=torch.long)
    true = sim[torch.arange(len(sim)), true_idx][:, None]
    return (sim >= true).sum(1).sub(1).numpy()


def topk_from_ranks(ranks: np.ndarray, ks=(1, 5)) -> dict:
    return {f"top{k}": float(np.mean(ranks < k)) for k in ks}


def topk_accuracy(pred: torch.Tensor, gallery: torch.Tensor, true_idx, ks=(1, 5)) -> dict:
    return topk_from_ranks(ranks_from_sim(similarity(pred, gallery), true_idx), ks)


def evaluate_sim(sim: torch.Tensor, true_idx, detail: bool = True) -> dict:
    """top-1/top-5/mean rank; with detail also every query's rank and its top-5 gallery items."""
    r = ranks_from_sim(sim, true_idx)
    out = topk_from_ranks(r)
    out["mean_rank"] = float(r.mean())
    if detail:
        out["ranks"] = r.astype(int).tolist()
        out["top5_idx"] = sim.topk(min(5, sim.shape[1]), dim=1).indices.tolist()
    return out
