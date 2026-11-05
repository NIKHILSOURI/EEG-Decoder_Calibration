"""B7: subject adapter -- only the spatial convolution is trained on the k context pairs."""
from __future__ import annotations

from src.baselines.finetune import adapt_encoder
from src.models.adapter import make_adapter


def adapt_spatial(enc, ctx_x, ctx_v, steps, lr, device, seed):
    return adapt_encoder(enc, ctx_x, ctx_v, steps, lr, device, seed, make=make_adapter)
