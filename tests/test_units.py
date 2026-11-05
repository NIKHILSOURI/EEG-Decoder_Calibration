"""Unit tests for every module (CPU only, no dataset needed)."""
from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.baselines.csls import csls, csls_centered, procrustes_mnn
from src.baselines.finetune import adapt_encoder
from src.baselines.adapter_ft import adapt_spatial
from src.baselines.knn import knn_predict
from src.baselines.ridge import _loo_error, batched_ridge, ridge_predict
from src.data.episodes import Bank, EpisodeSampler, context_indices
from src.data.synthetic_subjects import SynthParams, apply, apply_to_average, make_synthetic_set
from src.data.unified import (POSTERIOR17, SubjectData, average_by_image, concept_of, concept_split, electrode_group,
                              fit_channel_norm, images_of_concepts, load_subject, save_subject)
from src.eval.brainmaps import channel_groups, occlude, time_mask
from src.eval.controls import noise_like, permutation_test, shuffled_context
from src.eval.retrieval import evaluate_sim, ranks_from_sim, topk_accuracy
from src.models.eeg_encoder import EEGEncoder, clip_contrastive_loss
from src.models.icl_transformer import ICLDecoder, build_mask, icl_loss
from src.stats.tests import bootstrap_ci, holm, rank_biserial
from src.utils import safe_load_pickled


# ------------------------------------------------------------------ utils
def test_safe_load_npy_dict_and_raw_pickle(tmp_path):
    d = {"preprocessed_eeg_data": np.arange(24, dtype=np.float32).reshape(2, 3, 4), "ch_names": ["Oz", "Pz", "Cz"],
         "times": np.linspace(0, 1, 4)}
    np.save(tmp_path / "a.npy", d)
    with open(tmp_path / "b.npy", "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    for name in ("a.npy", "b.npy"):
        x = safe_load_pickled(tmp_path / name)
        assert np.array_equal(x["preprocessed_eeg_data"], d["preprocessed_eeg_data"])
        assert x["ch_names"] == d["ch_names"]
    np.save(tmp_path / "c.npy", np.ones(3))
    assert np.array_equal(safe_load_pickled(tmp_path / "c.npy"), np.ones(3))


class _Evil:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))


def test_safe_load_blocks_code(tmp_path):
    with open(tmp_path / "evil.npy", "wb") as f:
        pickle.dump({"x": _Evil()}, f)
    with pytest.raises(pickle.UnpicklingError):
        safe_load_pickled(tmp_path / "evil.npy")


# ------------------------------------------------------------------ unified format
def test_electrode_groups():
    assert electrode_group("Oz") == "occipital" and electrode_group("PO7") == "occipital"
    assert electrode_group("Pz") == "parietal" and electrode_group("CP1") == "parietal"
    assert electrode_group("FC5") == "central" and electrode_group("Cz") == "central"
    assert electrode_group("Fp1") == "frontal" and electrode_group("AFz") == "frontal"
    assert electrode_group("T7") == "temporal_L" and electrode_group("TP10") == "temporal_R"
    assert electrode_group("FT9") == "temporal_L"
    assert all(electrode_group(c) in ("occipital", "parietal") for c in POSTERIOR17)


def test_concepts_and_split():
    assert concept_of(np.array([0, 9, 10, 16539, 16540, 16739])).tolist() == [0, 0, 1, 1653, 1654, 1853]
    A, B = concept_split(0, 0.7)
    assert len(np.intersect1d(A, B)) == 0 and len(A) + len(B) == 1654
    imgs = images_of_concepts(B)
    assert len(imgs) == 10 * len(B) and set(concept_of(imgs)) == set(B)
    assert np.array_equal(concept_split(0, 0.7)[0], A)                 # deterministic


def test_average_and_norm_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((6, 3, 5)).astype(np.float32)
    img = np.array([2, 0, 2, 1, 0, 2])
    avg, u = average_by_image(eeg, img)
    assert u.tolist() == [0, 1, 2]
    np.testing.assert_allclose(avg[2], eeg[[0, 2, 5]].mean(0), rtol=1e-6)
    sd = SubjectData(3, eeg, img, eeg[:2], np.array([16540, 16541]), ["Oz", "Pz", "Cz"], np.arange(5) / 100, 100.0)
    save_subject(tmp_path, sd)
    back = load_subject(tmp_path, 3)
    assert back.train_eeg.shape == (6, 3, 5) and back.ch_names == ["Oz", "Pz", "Cz"]
    sub = load_subject(tmp_path, 3, channels=["Pz", "Oz"])
    np.testing.assert_allclose(np.asarray(sub.train_eeg[:, 0]), eeg[:, 1].astype(np.float16), rtol=1e-3)
    norm = fit_channel_norm([back])
    z = norm(np.asarray(back.train_eeg))
    np.testing.assert_allclose(z.mean(axis=(0, 2)), 0, atol=1e-5)
    np.testing.assert_allclose(z.std(axis=(0, 2)), 1, atol=1e-3)


# ------------------------------------------------------------------ synthetic subjects
def test_synthetic_identity_and_determinism():
    x = np.random.default_rng(0).standard_normal((4, 3, 10)).astype(np.float32)
    ident = SynthParams(np.eye(3, dtype=np.float32), 0, np.ones((3, 1), np.float32), 0.0, 1)
    np.testing.assert_allclose(apply(x, ident), x, atol=1e-6)
    p = make_synthetic_set(3, 2, seed=5, cfg=dict(mix_std=0.1, max_shift=3, gain_low=0.8, gain_high=1.2, noise_std=0.1))[0]
    a, b = apply(x, p, np.arange(4)), apply(x[2:], p, np.arange(2, 4))
    np.testing.assert_allclose(a[2:], b, atol=1e-6)                    # same trial -> same noise
    q = SynthParams(p.mix, p.shift, p.gain, 0.0, p.seed)                # noiseless: averaging commutes
    reps = x.reshape(2, 2, 3, 10)
    np.testing.assert_allclose(apply_to_average(reps.mean(1), q, np.array([2, 2])), apply(x, q).reshape(2, 2, 3, 10).mean(1),
                               atol=1e-5)
    big = np.zeros((4000, 3, 10), np.float32)
    nz = apply_to_average(big, SynthParams(np.eye(3, dtype=np.float32), 0, np.ones((3, 1), np.float32), 0.2, 3),
                          np.full(4000, 4))
    assert abs(nz.std() - 0.1) < 0.005                                  # 0.2 / sqrt(4)
    shifted = SynthParams(np.eye(3, dtype=np.float32), 2, np.ones((3, 1), np.float32), 0.0, 1)
    y = apply(x, shifted)
    assert np.all(y[..., :2] == 0) and np.allclose(y[..., 2:], x[..., :-2])


# ------------------------------------------------------------------ episodes
def _banks(n_sub=3, n_img=400, D=16, seed=0):
    rng = np.random.default_rng(seed)
    img = np.arange(n_img)                                             # 40 concepts
    return [Bank(f"s{s}", F.normalize(torch.randn(n_img, D), dim=-1), img) for s in range(n_sub)], \
        F.normalize(torch.as_tensor(rng.standard_normal((16740, D)), dtype=torch.float32), dim=-1)


def test_episode_sampler_no_concept_overlap():
    real, clip = _banks()
    synth = [Bank("x", F.normalize(torch.randn(400, 16), dim=-1), np.arange(400), True)]
    smp = EpisodeSampler(real, synth, clip, [0, 5, 25], n_query=4, synth_ratio=1.0, seed=0)
    for k in (0, 5, 25):
        bank, c, q, kk = smp.sample_idx(32, k)
        assert c.shape == (32, k) and q.shape == (32, 4) and kk == k
        cc, qc = smp.conc[c], smp.conc[q]
        assert not (cc[:, :, None] == qc[:, None, :]).any()
        for row in c:                                                  # no duplicates
            assert len(set(row.tolist())) == k
    ce, cv, qe, qv, _ = smp.sample(8, 5)
    assert ce.shape == (8, 5, 16) and torch.allclose(cv.norm(dim=-1), torch.ones(8, 5), atol=1e-4)
    bank, *_ = smp.sample_idx(4000, 5)
    assert 0.4 < (bank >= smp.n_real).float().mean() < 0.6             # 1:1 real:synthetic


def test_context_indices_nested_and_fixed(tmp_path):
    a = context_indices(1000, 10, 3, 0, tmp_path, "t_")
    b = context_indices(1000, 25, 3, 0)
    assert set(a) <= set(b) and np.array_equal(a, context_indices(1000, 10, 3, 0))
    assert not np.array_equal(a, context_indices(1000, 10, 4, 0))
    assert (tmp_path / "t_sub-03_k10_seed0.npy").exists()


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("C,T", [(63, 80), (32, 80), (17, 100)])
def test_encoder_shapes(C, T):
    enc = EEGEncoder(C, T, 1024)
    out = enc(torch.randn(5, C, T))
    assert out.shape == (5, 1024)
    assert sum(p.numel() for p in enc.parameters()) < 1.5e6
    loss = clip_contrastive_loss(out, F.normalize(torch.randn(5, 1024), dim=-1), enc.logit_scale)
    loss.backward()
    assert torch.isfinite(loss)


def test_mask_semantics():
    m = build_mask(3, 2, "cpu")
    assert m[:3, :3].all() and not m[:3, 3:].any()                     # context: set, blind to queries
    assert m[3, :3].all() and m[3, 3] and not m[3, 4]                  # query: context + itself only
    assert build_mask(0, 2, "cpu").tolist() == [[True, False], [False, True]]


def test_icl_properties():
    torch.manual_seed(0)
    D = 32
    ce, cv, qe = (F.normalize(torch.randn(2, 6, D), dim=-1), F.normalize(torch.randn(2, 6, D), dim=-1),
                  F.normalize(torch.randn(2, 3, D), dim=-1))
    pure = ICLDecoder(emb_dim=D, d_model=32, n_layers=2, n_heads=4, dropout=0.0, ridge_readout=False).eval()
    assert torch.allclose(pure(ce, cv, qe), qe, atol=1e-6)            # zero head -> zero-shot at init
    model = ICLDecoder(emb_dim=D, d_model=32, n_layers=2, n_heads=4, dropout=0.0).eval()
    out0 = model(ce, cv, qe)
    assert torch.allclose(out0, batched_ridge(ce, cv, qe, model.ridge_alphas), atol=1e-6)   # = ridge at init
    torch.nn.init.normal_(model.head.weight, std=0.1)
    out = model(ce, cv, qe)
    perm = torch.randperm(6)
    assert torch.allclose(out, model(ce[:, perm], cv[:, perm], qe), atol=1e-5)   # context order irrelevant
    qe2 = qe.clone(); qe2[:, 1] = F.normalize(torch.randn(2, D), dim=-1)
    out2 = model(ce, cv, qe2)
    assert torch.allclose(out[:, [0, 2]], out2[:, [0, 2]], atol=1e-5)  # queries independent
    single = model(ce, cv, qe[:, :1])
    assert torch.allclose(out[:, :1], single, atol=1e-5)
    o, attn = model(ce, cv, qe, return_attn=True)
    assert torch.allclose(o, out, atol=1e-5) and attn.shape == (2, 4, 9, 9)
    assert torch.allclose(attn[0, 0, 6, :6].sum(), attn[0, 0, 6].sum() - attn[0, 0, 6, 6])
    k0 = model(ce[:, :0], cv[:, :0], qe)
    assert k0.shape == qe.shape and torch.isfinite(k0).all()
    loss = icl_loss(out, F.normalize(torch.randn(2, 3, D), dim=-1), 0.05, 0.1)
    loss.backward()
    assert torch.isfinite(loss)


# ------------------------------------------------------------------ baselines
def test_ridge_large_alpha_is_zero_shot_and_recovers_map():
    torch.manual_seed(0)
    D, k = 16, 200
    E = F.normalize(torch.randn(k, D), dim=-1)
    Wtrue = torch.linalg.qr(torch.randn(D, D))[0]
    V = E @ Wtrue
    q = F.normalize(torch.randn(10, D), dim=-1)
    pred, info = ridge_predict(q, E, V, [1e-4, 1e-2, 1.0])
    assert torch.allclose(pred, F.normalize(q @ Wtrue, dim=-1), atol=1e-2)
    pred_zs, _ = ridge_predict(q, E[:5], V[:5], [1e9])
    assert torch.allclose(pred_zs, q, atol=1e-4)
    plain, _ = ridge_predict(q, E, V, [1e-4], identity_prior=False)
    assert torch.allclose(plain, F.normalize(q @ Wtrue, dim=-1), atol=1e-2)


def test_batched_ridge_matches_reference():
    torch.manual_seed(2)
    D, alphas = 24, [0.01, 0.1, 1.0, 10.0, 100.0]
    ce = F.normalize(torch.randn(3, 40, D), dim=-1)
    cv = F.normalize(ce @ (torch.eye(D) + 0.5 * torch.randn(D, D) / D ** 0.5) + 0.1 * torch.randn(3, 40, D), dim=-1)
    qe = F.normalize(torch.randn(3, 5, D), dim=-1)
    got = batched_ridge(ce, cv, qe, alphas)
    for b in range(3):
        ref, _ = ridge_predict(qe[b], ce[b], cv[b], alphas)
        assert torch.allclose(got[b], ref, atol=1e-4)
    assert torch.allclose(batched_ridge(ce[:, :1], cv[:, :1], qe, alphas), qe)


def test_ridge_loo_formula_matches_brute_force():
    torch.manual_seed(1)
    E, Y = torch.randn(12, 5).double(), torch.randn(12, 3).double()
    K, a = E @ E.t(), 0.7
    brute = []
    for i in range(12):
        m = torch.arange(12) != i
        coef = torch.linalg.solve(K[m][:, m] + a * torch.eye(11, dtype=K.dtype), Y[m])
        brute.append(((Y[i] - K[i, m] @ coef) ** 2).sum())
    assert abs(_loo_error(K, Y, a) - float(torch.stack(brute).mean())) < 1e-8


def test_knn_and_label_free():
    torch.manual_seed(0)
    D = 16
    E = F.normalize(torch.randn(30, D), dim=-1)
    V = F.normalize(E + 0.5, dim=-1)                                    # constant offset error
    q = F.normalize(torch.randn(8, D), dim=-1)
    pred, info = knn_predict(q, E, V, [0.05, 0.1, 1.0])
    assert pred.shape == (8, D) and info["lam"] in (0.0, 0.5, 1.0, 2.0)
    assert knn_predict(q, E[:1], V[:1], [0.1])[1]["lam"] == 0.0
    G = F.normalize(torch.randn(20, D), dim=-1)
    shifted = F.normalize(G + 0.8 * F.normalize(torch.randn(1, D), dim=-1), dim=-1)
    base = topk_accuracy(shifted, G, range(20))["top1"]
    assert topk_accuracy(F.normalize(shifted - shifted.mean(0) + G.mean(0), dim=-1), G, range(20))["top1"] >= base
    assert csls(shifted @ G.t()).shape == (20, 20)
    assert csls_centered(shifted, G).shape == (20, 20)
    assert procrustes_mnn(shifted, G).shape == (20, 20)


def test_finetune_and_adapter_change_only_allowed_weights():
    torch.manual_seed(0)
    enc = EEGEncoder(8, 80, 16).eval()
    x = np.random.default_rng(0).standard_normal((12, 8, 80)).astype(np.float32)
    v = F.normalize(torch.randn(12, 16), dim=-1)
    ft, info = adapt_encoder(enc, x, v, 20, 1e-3, torch.device("cpu"), 0)
    assert info["steps"] > 0
    before = {n: p.detach().clone() for n, p in enc.named_parameters()}
    ad, _ = adapt_spatial(enc, x, v, 20, 1e-2, torch.device("cpu"), 0)
    for n, p in ad.named_parameters():
        if not n.startswith("spatial"):
            assert torch.equal(p, before[n]), n                        # adapter: only the spatial conv moves
    assert not torch.equal(ad.spatial.weight, before["spatial.weight"])
    assert not torch.equal(ft.proj[0].weight, before["proj.0.weight"])  # fine-tune: everything may move
    for n, p in enc.named_parameters():
        assert torch.equal(p, before[n]), n                            # the shared encoder is never modified


# ------------------------------------------------------------------ evaluation and stats
def test_retrieval_ranks():
    sim = torch.eye(4)
    assert ranks_from_sim(sim, range(4)).tolist() == [0, 0, 0, 0]
    sim2 = torch.tensor([[0.1, 0.9], [0.5, 0.5]])
    assert ranks_from_sim(sim2, [0, 1]).tolist() == [1, 1]             # ties count against us
    r = evaluate_sim(sim, range(4))
    assert r["top1"] == 1.0 and r["top5_idx"][2][0] == 2


def test_controls_and_brainmaps():
    ctx_v = torch.arange(10.0)[:, None].repeat(1, 3)
    sh = shuffled_context(ctx_v, 0)
    assert not (sh[:, 0] == ctx_v[:, 0]).any() and sorted(sh[:, 0].tolist()) == ctx_v[:, 0].tolist()
    x = np.random.default_rng(0).standard_normal((50, 4, 20)).astype(np.float32) * np.array([1, 2, 3, 4])[None, :, None]
    nz = noise_like(x, 0)
    np.testing.assert_allclose(nz.std(axis=(0, 2)), x.std(axis=(0, 2)), rtol=0.1)
    perfect = permutation_test(torch.eye(200), np.arange(200), 200, 0)
    assert perfect["observed_top1"] == 1.0 and perfect["p_value"] < 0.01 and perfect["null_mean"] < 0.05
    t = np.arange(20) / 100
    m = time_mask(x, t, 50, 100)
    assert np.all(m[..., :5] == 0) and np.all(m[..., 10:] == 0) and np.array_equal(m[..., 5:10], x[..., 5:10])
    assert np.all(occlude(x, [1])[:, 1] == 0) and np.array_equal(occlude(x, [1])[:, 0], x[:, 0])
    g = channel_groups(["Oz", "Pz", "Cz", "Fz", "T7", "T8"])
    assert g == {"occipital": [0], "parietal": [1], "central": [2], "frontal": [3], "temporal_L": [4], "temporal_R": [5]}


def test_stats():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(holm(p), [0.04, 0.09, 0.09, 0.2])
    assert rank_biserial(np.array([2., 3, 4]), np.array([1., 1, 1])) == 1.0
    lo, hi = bootstrap_ci(np.array([1.0, 2, 3, 4, 5]))
    assert lo < 3 < hi
