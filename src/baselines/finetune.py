"""B6: fine-tune the whole encoder on the k context pairs (gradient updates per person).

Loss: symmetric InfoNCE among context pairs + cosine regression. BatchNorm statistics
are frozen (batches of k <= 200 are too small to re-estimate them). With k >= 10 a
20% split of the context is held out for early stopping, then the selected weights
are used; with k < 10 the final weights are used.

Paper: Section 3.4 (fine-tuning).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.adapter import make_finetune
from src.models.eeg_encoder import EEGEncoder, clip_contrastive_loss


def _freeze_bn(m: nn.Module) -> None:
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


def _loss(enc, x, v):
    z = enc(x)
    return clip_contrastive_loss(z, v, enc.logit_scale) + (1 - (F.normalize(z, dim=-1) * v).sum(1)).mean()


def adapt_encoder(enc: EEGEncoder, ctx_x: np.ndarray, ctx_v: torch.Tensor, steps: int, lr: float, device,
                  seed: int, make=make_finetune) -> tuple[EEGEncoder, dict]:
    """ctx_x: normalised rep-averaged EEG [k, C, T]; ctx_v: CLIP [k, D]."""
    k = len(ctx_x)
    model = make(enc).to(device)
    if k < 2:
        return model.eval(), {"steps": 0}
    g = np.random.default_rng(seed)
    x = torch.as_tensor(np.asarray(ctx_x, dtype=np.float32), device=device)
    v = ctx_v.to(device)
    if k >= 10:
        perm = g.permutation(k)
        n_val = max(2, int(0.2 * k))
        vi, ti = torch.as_tensor(perm[:n_val], device=device), torch.as_tensor(perm[n_val:], device=device)
    else:
        vi, ti = None, torch.arange(k, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    best, best_state, best_step = float("inf"), None, 0
    torch.manual_seed(seed)
    for step in range(1, steps + 1):
        model.train()
        _freeze_bn(model)
        loss = _loss(model, x[ti], v[ti])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if vi is not None and (step % 10 == 0 or step == steps):
            model.eval()
            with torch.no_grad():
                vl = (1 - (model.embed(x[vi]) * v[vi]).sum(1)).mean().item()
            if vl < best:
                best, best_state, best_step = vl, copy.deepcopy(model.state_dict()), step
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), {"steps": best_step if vi is not None else steps, "val_cos_loss": best}
