"""Sanity controls (E5). C1-C3 change the inputs; C4 is a label-permutation test."""
from __future__ import annotations

import numpy as np
import torch


def shuffled_context(ctx_v: torch.Tensor, seed: int) -> torch.Tensor:
    """C1: CLIP vectors randomly permuted across context items (pairs broken)."""
    if len(ctx_v) < 2:
        return ctx_v
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ctx_v), generator=g)
    # make it a derangement-ish permutation: no item keeps its own label
    while len(ctx_v) > 1 and (perm == torch.arange(len(ctx_v))).any():
        perm = torch.randperm(len(ctx_v), generator=g)
    return ctx_v[perm]


def noise_like(x: np.ndarray, seed: int) -> np.ndarray:
    """C2: Gaussian noise with the per-channel mean and variance of x [N, C, T]."""
    rng = np.random.default_rng(seed)
    mu = x.mean(axis=(0, 2), keepdims=True)
    sd = x.std(axis=(0, 2), keepdims=True)
    return (mu + sd * rng.standard_normal(x.shape)).astype(np.float32)


def permutation_test(sim: torch.Tensor, true_idx, n_perm: int, seed: int) -> dict:
    """C4: top-1 under random re-assignment of test labels -> null distribution."""
    pred = sim.argmax(1).numpy()
    true_idx = np.asarray(true_idx)
    obs = float(np.mean(pred == true_idx))
    rng = np.random.default_rng(seed)
    null = np.array([np.mean(pred == rng.permutation(true_idx)) for _ in range(n_perm)])
    return {"observed_top1": obs, "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
            "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm))}
