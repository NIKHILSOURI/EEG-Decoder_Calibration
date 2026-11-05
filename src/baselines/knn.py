"""B4: nearest neighbours on the k context pairs.

Residual form: the query's zero-shot embedding is corrected by the softmax-weighted
average error (v_i - e_i) of its nearest context trials:
    v_hat = normalise(e_q + lam * sum_i w_i (v_i - e_i)),  w = softmax(cos(e_q, e_i) / tau)
tau and lam are chosen by leave-one-out on the context alone, scored by the LOO
retrieval margin (see ridge.py); lam = 0 is zero-shot.
"""
from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from src.baselines.ridge import loo_margin


def _predict(q_e, ctx_e, ctx_v, tau, lam, exclude_self: bool = False):
    sim = q_e @ ctx_e.t() / tau
    if exclude_self:
        sim.fill_diagonal_(float("-inf"))
    w = sim.softmax(1)
    return F.normalize(q_e + lam * w @ (ctx_v - ctx_e), dim=-1)


def knn_predict(q_e: torch.Tensor, ctx_e: torch.Tensor, ctx_v: torch.Tensor, temps, lams=(0.0, 0.5, 1.0, 2.0)):
    k = len(ctx_e)
    if k < 3:
        return F.normalize(q_e, dim=-1), {"tau": None, "lam": 0.0}
    best, arg = -2.0, (temps[0], 0.0)
    for tau, lam in itertools.product(temps, lams):
        score = float(loo_margin(_predict(ctx_e, ctx_e, ctx_v, tau, lam, exclude_self=True), ctx_v))
        if score > best + 1e-9:
            best, arg = score, (tau, lam)
    return _predict(q_e, ctx_e, ctx_v, *arg), {"tau": arg[0], "lam": arg[1], "loo_margin": best}
