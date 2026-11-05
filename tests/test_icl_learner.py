"""The ICL decoder in isolation: banks where each subject distorts the embedding space
by its own linear map plus noise. Checks, on a person never seen in meta-training:
  * the decoder (with its ridge readout) is at least as good as closed-form ridge,
  * it clearly beats zero-shot, and shuffling the context labels removes the gain.
Validation uses a separate person, so checkpoint selection cannot reward memorising
the training people."""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from src.baselines.ridge import ridge_predict
from src.data.episodes import Bank, EpisodeSampler
from src.eval.controls import shuffled_context
from src.eval.retrieval import topk_accuracy
from src.train.train_icl import icl_predict, make_val_set, train_icl

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def _world(D=32, n_sub=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_img = 16740
    conc = torch.randn(1854, D, generator=g)
    cid = torch.as_tensor(np.concatenate([np.arange(16540) // 10, 1654 + np.arange(200)]))
    clip = F.normalize(conc[cid] + 0.5 * torch.randn(n_img, D, generator=g), dim=-1)

    def subject():
        A = torch.eye(D) + 1.2 * torch.randn(D, D, generator=g) / np.sqrt(D)
        return lambda v: F.normalize(v @ A + 1.5 * torch.randn(len(v), D, generator=g) / np.sqrt(D), dim=-1)
    return clip, [subject() for _ in range(n_sub)]


def test_icl_with_ridge_readout_generalises_to_new_person():
    torch.manual_seed(0)
    clip, subs = _world()
    imgs = np.arange(0, 5000)
    banks = [Bank(f"s{i}", f(clip[imgs]), imgs) for i, f in enumerate(subs[:-2])]
    val_imgs = np.arange(5000, 6000)
    val = [make_val_set(Bank("v", subs[-2](clip[val_imgs]), val_imgs), clip, k=50, n_way=50, seed=i) for i in range(3)]
    cfg = dict(d_model=64, n_layers=3, n_heads=4, mlp_ratio=4, dropout=0.1, k_values=[0, 10, 25, 50, 100],
               queries_per_episode=8, episodes_per_batch=32, steps=int(os.environ.get("ICL_STEPS", 1500)),
               lr=3e-4, weight_decay=0.01, warmup=100, cos_loss_weight=0.1, temperature=0.05, val_every=250,
               amp=False, ridge_readout=True, ridge_alphas=ALPHAS)
    smp = EpisodeSampler(banks, [], clip, cfg["k_values"], 8, 0.0, seed=0)
    model, info = train_icl(smp, cfg, torch.device("cpu"), val, seed=0)
    f = subs[-1]                                           # never seen
    pool = np.arange(6000, 16540)
    pe, te, gal = f(clip[pool]), f(clip[16540:]), clip[16540:]
    rng = np.random.default_rng(0)
    acc, ridge = {}, {}
    for k in (10, 50, 100):
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        acc[k] = topk_accuracy(icl_predict(model, pe[idx], clip[pool[idx]], te, "cpu"), gal, range(200))["top1"]
        ridge[k] = topk_accuracy(ridge_predict(te, pe[idx], clip[pool[idx]], ALPHAS)[0], gal, range(200))["top1"]
        if k == 100:
            shuf = topk_accuracy(icl_predict(model, pe[idx], shuffled_context(clip[pool[idx]], 0), te, "cpu"),
                                 gal, range(200))["top1"]
    zero = topk_accuracy(te, gal, range(200))["top1"]
    print("zero", zero, "icl", acc, "ridge", ridge, "shuffled@100", shuf, "best val", info["best_val_top1"])
    assert acc[100] >= ridge[100] - 0.03
    assert acc[100] > zero + 0.1 and acc[100] > shuf + 0.1
