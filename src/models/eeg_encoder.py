"""NICE-style temporal-spatial convolution encoder (Song et al. 2024), scaled to 100 Hz input.

[B, C, T] -> temporal conv -> avg-pool -> spatial conv over all channels -> 1x1 conv
-> flatten -> Linear -> LayerNorm -> [B, D] (D = CLIP dim).
The spatial conv is the subject-sensitive layer that the adapter baseline replaces.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGEncoder(nn.Module):
    def __init__(self, n_channels: int, n_times: int, out_dim: int = 1024, n_filters: int = 40,
                 temporal_kernel: int = 10, pool_kernel: int = 20, pool_stride: int = 4,
                 dropout: float = 0.5, temperature_init: float = 0.07, **_):
        super().__init__()
        self.n_channels, self.n_times = n_channels, n_times
        self.temporal = nn.Sequential(
            nn.Conv2d(1, n_filters, (1, temporal_kernel)),
            nn.AvgPool2d((1, pool_kernel), (1, pool_stride)),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
        )
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1))
        self.post = nn.Sequential(
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv2d(n_filters, n_filters, (1, 1)),
        )
        t_out = (n_times - temporal_kernel + 1 - pool_kernel) // pool_stride + 1
        if t_out < 1:
            raise ValueError(f"n_times={n_times} too short for the kernel settings")
        self.proj = nn.Sequential(nn.Linear(n_filters * t_out, out_dim), nn.LayerNorm(out_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature_init)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.temporal(x.unsqueeze(1))          # [B, F, C, T']
        h = self.post(self.spatial(h))             # [B, F, 1, T']
        return h.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unnormalised embedding [B, D]."""
        return self.proj(self.features(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=-1)


def clip_contrastive_loss(eeg_emb: torch.Tensor, img_emb: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE between L2-normalised EEG and image embeddings.
    Duplicate images in a batch are treated as positives of each other."""
    # always 32-bit: under 16-bit autocast 0.9999 rounds to 1.0, no row has a positive -> 0/0
    with torch.autocast(eeg_emb.device.type, enabled=False):
        e = F.normalize(eeg_emb.float(), dim=-1)
        v = F.normalize(img_emb.float(), dim=-1)
        scale = logit_scale.float().exp().clamp(max=100)
        logits = scale * e @ v.t()
        same = (v @ v.t()) > 0.9999               # identical image rows
        target = same.float() / same.float().sum(1, keepdim=True)
        return 0.5 * (torch.sum(-target * F.log_softmax(logits, 1), 1).mean()
                      + torch.sum(-target * F.log_softmax(logits.t(), 1), 1).mean())


@torch.no_grad()
def encode_array(enc: EEGEncoder, x, device, batch_size: int = 1024, normalise: bool = True) -> torch.Tensor:
    """Encode a numpy/tensor array [N, C, T] in batches -> CPU tensor [N, D]."""
    enc.eval()
    out = []
    for s in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[s:s + batch_size], dtype=torch.float32, device=device)
        z = enc(xb)
        out.append((F.normalize(z, dim=-1) if normalise else z).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, enc.proj[0].out_features)
