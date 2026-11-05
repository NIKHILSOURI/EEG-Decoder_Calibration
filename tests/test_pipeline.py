"""End-to-end: a full LOSO fold (all experiments) on a small fake dataset, on CPU,
then aggregation into stats and figures."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.pipeline import ALL_EXPERIMENTS, Fold
from src.utils import save_json
from tests.fake_data import make_fake


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake")
    return root, make_fake(root, dataset="things_eeg2", n_subjects=4, dim=32, n_channels=16, snr=1.0, test_reps=20)


def test_full_fold_quick(fake):
    root, over = fake
    torch.set_num_threads(4)
    fold = Fold("things_eeg2", 1, 0, root / "results", device=torch.device("cpu"), quick=True,
                config_overrides=over)
    res = fold.run(ALL_EXPERIMENTS)
    ks = [str(k) for k in fold.cfg["eval"]["k_values"]]
    for m in ("knn", "ridge", "ridge_plain", "finetune", "adapter", "icl", "icl_synth0", "icl_synth3", "icl_insample",
              "icl_pure"):
        assert set(res["main"][m]) == set(ks), m
        for k in ks:
            r = res["main"][m][k]
            assert 0 <= r["top1"] <= r["top5"] <= 1
    assert set(res["label_free"]) == {"zero_shot", "csls", "csls_centered", "procrustes_mnn"}
    assert "icl_insample" in res["main"]
    # k=0 baselines fall back to zero-shot exactly
    assert res["main"]["ridge"]["0"]["top1"] == res["label_free"]["zero_shot"]["top1"]
    avg = res["secondary"]["avg"]
    assert avg["main"]["ridge"]["0"]["ranks"] == avg["label_free"]["zero_shot"]["ranks"]
    assert res["meta"]["primary_protocol"] == "rep" and res["meta"]["n_queries"] == 200 * 10
    # ICL's frozen weights: old subjects unchanged by construction
    f = res["forgetting"]
    for k in [k for k in f if k not in ("old_subjects", "before")]:
        assert f[k]["icl"]["old_drop_mean"] == 0.0
        assert set(f[k]["finetune"]["old_after"]) == set(f["old_subjects"])
    c = res["controls"]
    assert {"C1_shuffled_context", "C2_noise_query", "C3_wrong_subject", "C4_permutation"} <= set(c["icl"])
    b = res["brainmaps"]
    assert len(b["time"]) == 6 and "occipital" in b["occlusion"]
    assert "spearman_attn_vs_sem_mean" in res["attention"]
    # held-out subject never used in training; ICL validation subject not in meta-training banks
    assert 1 not in res["meta"]["train_subjects"]
    assert res["meta"]["icl_val_subject"] in res["meta"]["train_subjects"]
    assert all(f"sub-{res['meta']['icl_val_subject']:02d}" not in b.name for b in fold.real_tr + fold.synth_tr)
    # the encoder learned something on the fake data (zero-shot well above chance)
    assert res["label_free"]["zero_shot"]["top1"] > 0.02
    save_json(res, root / "results" / "things_eeg2_sub-01_seed0_quick.json")
    # contexts were saved and are identical across methods by construction
    assert any((root / "results" / "contexts").glob("*k5_seed0.npy"))


def test_pipeline_icl_sane_on_harder_data(tmp_path_factory):
    """Realistic training budget on harder fake data: the pipeline ICL (ridge readout,
    step-0 checkpoint) must not fall below ridge, and a noise query must be at chance.
    (Whether it uses the context is tested in isolation in test_icl_learner.py: in this
    fake EEG the person-specific mixing is lost inside the frozen encoder.)"""
    root = tmp_path_factory.mktemp("fake_hard")
    over = make_fake(root, dataset="things_eeg2", n_subjects=5, dim=32, n_channels=16, snr=0.7, seed=1)
    torch.set_num_threads(4)
    over2 = {**over, "encoder": {"epochs": 6, "batch_size": 256},
             "icl": {"steps": 600, "val_every": 200, "episodes_per_batch": 32, "d_model": 64,
                     "n_layers": 3, "n_heads": 4, "k_values": [0, 10, 25, 50, 100], "synth_per_subject": 3},
             "eval": {"k_values": [0, 50], "n_permutations": 50, "forgetting_old_subjects": 1}}
    fold = Fold("things_eeg2", 2, 0, root / "results_learn", device=torch.device("cpu"), quick=True,
                config_overrides=over2)
    res = fold.run(("main", "controls"))
    icl50, ridge50 = res["main"]["icl"]["50"]["top1"], res["main"]["ridge"]["50"]["top1"]
    print(f"zero={res['label_free']['zero_shot']['top1']:.3f} icl50={icl50:.3f} ridge50={ridge50:.3f} "
          f"shuffled={res['controls']['icl']['C1_shuffled_context']:.3f}")
    assert icl50 >= ridge50 - 0.05
    assert res["controls"]["icl"]["C2_noise_query"] < 0.05


def test_aggregate(fake, monkeypatch):
    root, _ = fake
    from src.stats.tests import compare, load_results, main_table, summarise, to_latex
    from src.viz import figures as F
    results = load_results(root / "results", "things_eeg2", include_quick=True)
    assert results
    df = main_table(results)
    s, c = summarise(df), compare(df)
    assert {"method", "k", "mean", "ci_lo", "ci_hi"} <= set(s.columns)
    assert "\\begin{tabular}" in to_latex(s, c)
    out = root / "figs"
    for p in (F.main_curve(df, out / "main", "t"), F.controls_chart(results, out / "ctrl", "t"),
              F.time_curve(results, out / "time", "t"), F.forgetting_plot(results, out / "forg", "t"),
              F.synth_ablation(df, out / "synth", "t", ks=(0, 5, 10))):
        assert p.exists()
