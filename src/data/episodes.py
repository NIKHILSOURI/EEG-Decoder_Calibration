"""Episode sampling for in-context meta-training, and fixed context sets for evaluation.

Training episodes come from embedding banks (one per real or synthetic training
subject) over a shared image set (concept split B). Query images are drawn first
and every image of their concepts is removed from the context pool, matching the
test situation where query concepts never occur in the context. Sampling is
vectorised on the device: one call returns a whole batch of episodes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.data.unified import concept_of


@dataclass
class Bank:
    """Embeddings of one (real or synthetic) subject: emb[i] is the encoder output for image img[i]."""
    name: str
    emb: torch.Tensor     # [n, D] unit norm
    img: np.ndarray       # [n] global image idx
    synthetic: bool = False


def common_images(banks: list[Bank]) -> np.ndarray:
    imgs = banks[0].img
    for b in banks[1:]:
        imgs = np.intersect1d(imgs, b.img)
    return imgs


def align(bank: Bank, imgs: np.ndarray) -> torch.Tensor:
    pos = {int(i): r for r, i in enumerate(bank.img)}
    return bank.emb[torch.as_tensor([pos[int(i)] for i in imgs])]


class EpisodeSampler:
    def __init__(self, real: list[Bank], synth: list[Bank], clip: torch.Tensor, k_values: list[int],
                 n_query: int, synth_ratio: float, seed: int, device="cpu"):
        self.device = torch.device(device)
        banks = real + (synth if synth_ratio > 0 else [])
        self.img = common_images(banks)
        self.emb = torch.stack([align(b, self.img) for b in banks]).to(self.device, torch.float16)  # [S, n, D]
        self.n_real, self.n_synth = len(real), len(banks) - len(real)
        self.p_synth = synth_ratio / (1.0 + synth_ratio) if self.n_synth else 0.0
        self.clip = clip
        self.clip_img = clip[torch.as_tensor(self.img)].to(self.device)                       # [n, D]
        self.conc = torch.as_tensor(concept_of(self.img), device=self.device)
        self.k_values, self.n_query = list(k_values), n_query
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        n_conc = len(torch.unique(self.conc))
        if n_conc <= n_query:
            raise ValueError("too few concepts for the query size")

    def sample(self, batch: int, k: int | None = None, device=None):
        bank, c, q, k = self.sample_idx(batch, k)
        ce = self.emb[bank[:, None], c].float()
        qe = self.emb[bank[:, None], q].float()
        out = (ce, self.clip_img[c], qe, self.clip_img[q])
        if device is not None:
            out = tuple(t.to(device, non_blocking=True) for t in out)
        return (*out, k)

    def sample_idx(self, batch: int, k: int | None = None):
        """Bank per episode [B], context rows [B, k], query rows [B, Q] (rows index self.img)."""
        k = int(self.rng.choice(self.k_values)) if k is None else int(k)
        dev, g = self.device, self.gen
        # which bank each episode uses
        is_synth = torch.rand(batch, generator=g, device=dev) < self.p_synth
        real_pick = torch.randint(0, self.n_real, (batch,), generator=g, device=dev)
        synth_pick = (self.n_real + torch.randint(0, max(1, self.n_synth), (batch,), generator=g, device=dev))
        bank = torch.where(is_synth, synth_pick, real_pick)
        n = len(self.img)
        scores = torch.rand(batch, n, generator=g, device=dev)
        q = scores.topk(self.n_query, dim=1).indices                                    # [B, Q]
        qc = self.conc[q]                                                               # [B, Q]
        clash = (self.conc[None, :, None] == qc[:, None, :]).any(-1)                    # [B, n]
        scores = scores.masked_fill(clash, -1.0)
        c = scores.topk(k, dim=1).indices if k > 0 else torch.zeros(batch, 0, dtype=torch.long, device=dev)
        return bank, c, q, k


def context_indices(n_pool: int, k: int, subject: int, seed: int, save_dir: str | Path | None = None,
                    tag: str = "") -> np.ndarray:
    """Fixed context rows for (subject, k, seed); identical for every method.
    Nested: the k=5 context is a subset of the k=10 one, and so on."""
    perm = np.random.default_rng((subject, seed, 7919)).permutation(n_pool)
    idx = np.sort(perm[:k]) if k > 0 else np.zeros(0, dtype=np.int64)
    if save_dir is not None:
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / f"{tag}sub-{subject:02d}_k{k}_seed{seed}.npy", idx)
    return idx
