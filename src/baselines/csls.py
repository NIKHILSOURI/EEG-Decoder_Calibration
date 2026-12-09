"""Label-free, transductive recalibration baselines (use all unlabelled test queries at once).

B3  CSLS: cross-domain similarity local scaling (hubness correction).
B3c Centering + CSLS: shift the query cloud onto the gallery mean first
    (a simple form of the subject-adaptive alignment in SATTC / SCORE).
B3p Procrustes-MNN: iteratively fit an orthogonal map on mutual nearest
    neighbours between queries and gallery, shrunk towards the identity
    (a label-free landmark alignment in the spirit of SCORE).

Paper: Section 3.4 (scoring without labels).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.eval.retrieval import similarity


def csls(sim: torch.Tensor, k: int = 10) -> torch.Tensor:
    k_q, k_g = min(k, sim.shape[1]), min(k, sim.shape[0])
    r_q = sim.topk(k_q, dim=1).values.mean(1, keepdim=True)     # query hubness
    r_g = sim.topk(k_g, dim=0).values.mean(0, keepdim=True)     # gallery hubness
    return 2 * sim - r_q - r_g


def bank_csls(q_e: torch.Tensor, gallery: torch.Tensor, bank: torch.Tensor, k: int = 10, device="cpu") -> torch.Tensor:
    """Not transductive: gallery hubness comes from a bank of the person's unlabelled training EEG,
    so one query can be scored alone."""
    sim = q_e @ gallery.t()
    r_q = sim.topk(min(k, sim.shape[1]), dim=1).values.mean(1, keepdim=True)
    g = gallery.to(device) @ bank.to(device).t()
    r_g = g.topk(min(k, g.shape[1]), dim=1).values.mean(1).cpu()[None]
    return 2 * sim - r_q - r_g


def center(q_e: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    return F.normalize(q_e - q_e.mean(0, keepdim=True) + gallery.mean(0, keepdim=True), dim=-1)


def csls_centered(q_e: torch.Tensor, gallery: torch.Tensor, k: int = 10) -> torch.Tensor:
    return csls(similarity(center(q_e, gallery), gallery), k)


def procrustes_mnn(q_e: torch.Tensor, gallery: torch.Tensor, k: int = 10, iters: int = 5,
                   shrink: float = 0.5) -> torch.Tensor:
    x = center(q_e, gallery)
    g = F.normalize(gallery.float(), dim=-1)
    for _ in range(iters):
        s = csls(similarity(x, g), k)
        fwd, bwd = s.argmax(1), s.argmax(0)
        mutual = torch.nonzero(bwd[fwd] == torch.arange(len(fwd))).squeeze(1)
        if len(mutual) < 2:
            break
        a, b = x[mutual], g[fwd[mutual]]
        u, _, vt = torch.linalg.svd(a.t() @ b, full_matrices=False)
        w = u @ vt                                             # orthogonal map, a @ w ~ b
        x = F.normalize((1 - shrink) * x + shrink * (x @ w), dim=-1)
    return csls(similarity(x, g), k)
