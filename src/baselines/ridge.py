"""B5: closed-form ridge regression from encoder embedding to CLIP on the k context pairs.

Two forms (both solved in the dual, k x k, since k << D):
  identity-prior ("ridge"):   W = argmin ||V - E W||^2 + a ||W - I||^2
                              v_hat = e_q + e_q E^T (E E^T + a I)^-1 (V - E)
                              (shrinks to the zero-shot encoder as a -> inf)
  plain ("ridge_plain"):      W = argmin ||V - E W||^2 + a ||W||^2

Alpha is chosen on the context alone by exact leave-one-out (kernel-ridge LOO formula),
scored by the LOO *retrieval margin*: how much closer each held-out context item's
prediction is to its own image than to the other context images. (Squared error would
reward shifting every prediction towards the mean CLIP vector, which lowers error but
destroys retrieval.) `batched_ridge` is the same identity-prior estimator for a batch
of episodes; the ICL decoder uses it as a closed-form readout of its context.

Paper: Section 3.4 (embedding corrections).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IDENTITY_ALPHA = 1e6   # candidate that reproduces the zero-shot prediction


def loo_margin(pred: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """pred, V: [..., k, D] -> [...]: mean cos(pred_i, v_i) - mean_{j!=i} cos(pred_i, v_j)."""
    S = F.normalize(pred, dim=-1) @ F.normalize(V, dim=-1).transpose(-1, -2)
    k = S.shape[-1]
    diag = torch.diagonal(S, dim1=-2, dim2=-1)
    off = (S.sum(-1) - diag) / (k - 1)
    return (diag - off).mean(-1)


def _loo_pred(K: torch.Tensor, Y: torch.Tensor, alpha: float) -> torch.Tensor:
    """Leave-one-out predictions of Y [..., k, D] for kernel ridge with Gram K [..., k, k]."""
    k = K.shape[-1]
    eye = torch.eye(k, dtype=K.dtype, device=K.device)
    H = K @ torch.linalg.inv(K + alpha * eye)
    resid = (Y - H @ Y) / (1 - torch.diagonal(H, dim1=-2, dim2=-1)).clamp(min=1e-6)[..., None]
    return Y - resid


def _loo_error(K: torch.Tensor, Y: torch.Tensor, alpha: float) -> float:
    """Mean squared LOO error (kept for reference / tests)."""
    return float(((Y - _loo_pred(K, Y, alpha)) ** 2).sum(-1).mean())


def ridge_predict(q_e: torch.Tensor, ctx_e: torch.Tensor, ctx_v: torch.Tensor, alphas,
                  identity_prior: bool = True):
    k = len(ctx_e)
    if k < 3:
        return F.normalize(q_e, dim=-1), {"alpha": None}
    E, V = ctx_e.double(), ctx_v.double()
    Y = V - E if identity_prior else V
    K = E @ E.t()
    cands = list(alphas) + ([IDENTITY_ALPHA] if identity_prior else [])
    score = {}
    for a in cands:
        loo = _loo_pred(K, Y, a) + (E if identity_prior else 0)
        score[a] = float(loo_margin(loo, V))
    a = max(score, key=score.get)
    coef = torch.linalg.solve(K + a * torch.eye(k, dtype=K.dtype, device=K.device), Y)     # [k, D]
    pred = q_e.double() @ E.t() @ coef
    if identity_prior:
        pred = pred + q_e.double()
    return F.normalize(pred.float(), dim=-1), {"alpha": a, "loo_margin": score[a]}


@torch.no_grad()
def batched_ridge(ctx_e: torch.Tensor, ctx_v: torch.Tensor, q_e: torch.Tensor, alphas) -> torch.Tensor:
    """Identity-prior ridge for every episode of a batch, alpha chosen per episode by the
    LOO retrieval margin. ctx_e, ctx_v: [B, k, D]; q_e: [B, Q, D] -> [B, Q, D] unit norm.
    k < 3 returns q_e (zero-shot)."""
    B, k, _ = ctx_e.shape
    if k < 3:
        return F.normalize(q_e, dim=-1)
    # float32 on purpose (fp64 is slow on consumer GPUs); alpha >= 0.01 keeps K + aI well conditioned.
    # Never 16-bit: the caller may be inside autocast, and IDENTITY_ALPHA does not fit in float16.
    with torch.autocast(ctx_e.device.type, enabled=False):
        E, V = ctx_e.float(), ctx_v.float()
        Y = V - E
        K = E @ E.transpose(1, 2)                                          # [B, k, k]
        eye = torch.eye(k, dtype=K.dtype, device=K.device)
        cands = torch.tensor(list(alphas) + [IDENTITY_ALPHA], dtype=K.dtype, device=K.device)
        scores = torch.stack([loo_margin(_loo_pred(K, Y, float(a)) + E, V) for a in cands])   # [A, B]
        a_sel = cands[scores.argmax(0)]                                    # [B]
        coef = torch.linalg.solve(K + a_sel[:, None, None] * eye, Y)       # [B, k, D]
        pred = q_e.float() + (q_e.float() @ E.transpose(1, 2)) @ coef
        return F.normalize(pred, dim=-1)
