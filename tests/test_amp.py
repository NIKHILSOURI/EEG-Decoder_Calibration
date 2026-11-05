"""Mixed precision only switches on with a GPU, so the CPU tests cannot see 16-bit bugs.
Losses and the ridge solve must give the same result inside and outside autocast, and a
real training step must stay finite. Skipped without CUDA."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.baselines.ridge import batched_ridge
from src.data.unified import SubjectData, fit_channel_norm
from src.models.eeg_encoder import clip_contrastive_loss
from src.models.icl_transformer import ICLDecoder, icl_loss
from src.train.train_encoder import train_encoder

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def amp():
    return torch.autocast("cuda", dtype=torch.float16)


def unit(*shape):
    return F.normalize(torch.randn(*shape, device=DEV), dim=-1)


def test_encoder_loss_same_under_amp():
    torch.manual_seed(0)
    e, v, scale = torch.randn(512, 1024, device=DEV), unit(512, 1024), torch.tensor(2.66, device=DEV)
    v[1] = v[0]                                            # a duplicate image is still a positive
    plain = clip_contrastive_loss(e, v, scale)
    with amp():
        mixed = clip_contrastive_loss(e, v, scale)
    assert torch.isfinite(mixed)
    assert abs(plain.item() - mixed.item()) < 1e-5


def test_icl_loss_same_under_amp():
    torch.manual_seed(0)
    p, t = unit(16, 8, 1024), unit(16, 8, 1024)
    plain = icl_loss(p, t, 0.05, 0.1)
    with amp():
        mixed = icl_loss(p, t, 0.05, 0.1)
    assert torch.isfinite(mixed)
    assert abs(plain.item() - mixed.item()) < 1e-5


def test_batched_ridge_same_under_amp():
    torch.manual_seed(0)
    ce, cv, qe = unit(4, 50, 1024), unit(4, 50, 1024), unit(4, 8, 1024)
    plain = batched_ridge(ce, cv, qe, ALPHAS)
    with amp():
        mixed = batched_ridge(ce, cv, qe, ALPHAS)
    assert mixed.dtype == torch.float32 and torch.isfinite(mixed).all()
    assert torch.allclose(plain, mixed, atol=1e-5)


def test_icl_forward_and_step_under_amp():
    torch.manual_seed(0)
    model = ICLDecoder(emb_dim=1024, d_model=64, n_layers=2, n_heads=4, ridge_alphas=ALPHAS).to(DEV)
    model.train()
    scaler = torch.amp.GradScaler("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ce, cv, qe, qv = unit(8, 25, 1024), unit(8, 25, 1024), unit(8, 8, 1024), unit(8, 8, 1024)
    before = model.head.weight.clone()
    with amp():
        v_hat = model(ce, cv, qe)
    assert torch.isfinite(v_hat).all()
    loss = icl_loss(v_hat.float(), qv, 0.05, 0.1)
    scaler.scale(loss).backward()
    scaler.step(opt)
    assert not torch.equal(before, model.head.weight)       # the step was not skipped


def test_train_encoder_finite_and_learns_on_gpu():
    rng = np.random.default_rng(0)
    n_img, reps, C, T, D = 400, 2, 16, 80, 64
    clip = rng.standard_normal((n_img, D)).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    W = rng.standard_normal((D, C * T)).astype(np.float32)
    img = np.repeat(np.arange(n_img), reps)
    x = (clip[img] @ W + rng.standard_normal((len(img), C * T))).reshape(-1, C, T).astype(np.float32)
    sd = SubjectData(1, x, img, x[:10], img[:10], [f"E{i}" for i in range(C)], np.arange(T) / 100.0, 100.0)
    cfg = {"n_filters": 16, "temporal_kernel": 10, "pool_kernel": 20, "pool_stride": 4, "dropout": 0.1,
           "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "epochs": 6, "rep_subset_aug": True}
    _, info = train_encoder([sd], torch.from_numpy(clip), fit_channel_norm([sd]), cfg, 0, DEV, verbose=False)
    losses = [h["train_loss"] for h in info["history"]]
    assert np.isfinite(losses).all(), losses
    assert losses[-1] < losses[0]
