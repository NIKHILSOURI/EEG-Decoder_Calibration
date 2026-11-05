"""Calibration benchmark: a full fold on a small fake dataset on CPU, plus its leakage rules."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.baselines.csls import bank_csls
from src.bench import BenchFold, run_and_save
from src.features.targets import load_target
from src.utils import load_json
from tests.fake_data import make_fake


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake")
    over = make_fake(root, dataset="things_eeg2", n_subjects=4, dim=32, n_channels=16, snr=1.0, test_reps=20)
    clip = np.load(root / "clip" / "things_eeg2.npy").astype(np.float32)
    rng = np.random.default_rng(0)
    layers = root / "layers"
    layers.mkdir()
    for L in (4, 8, 12, 16, 20, 24, 28, 32):
        x = clip + 0.1 * rng.standard_normal(clip.shape)
        np.save(layers / f"L{L}_mean.npy", (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16))
    over["bench"] = {"layer_dir": str(layers)}
    return root, over


def test_target_centres_on_training_images_only(fake):
    root, over = fake
    d = over["bench"]["layer_dir"]
    T = load_target("L12_mean+L16_mean~c", "things_eeg2", d, over["clip"]["cache_dir"])
    assert T.shape[1] == 64 and torch.allclose(T.norm(dim=1), torch.ones(len(T)), atol=1e-4)
    x = np.load(f"{d}/L12_mean.npy").astype(np.float32)
    keep = x.copy()
    x[16540:] = 0.5                         # changing the test images must not move the training targets
    np.save(f"{d}/L12_mean.npy", x.astype(np.float16))
    T2 = load_target("L12_mean+L16_mean~c", "things_eeg2", d, over["clip"]["cache_dir"])
    np.save(f"{d}/L12_mean.npy", keep.astype(np.float16))
    assert torch.allclose(T[:16540], T2[:16540], atol=1e-4)
    with pytest.raises(ValueError):
        load_target("L12_mean~x", "things_eeg2", d)


def test_bank_csls_scores_one_query_alone():
    g = torch.nn.functional.normalize(torch.randn(20, 8), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(50, 8), dim=-1)
    assert torch.allclose(bank_csls(q, g, b, 5)[3:4], bank_csls(q[3:4], g, b, 5), atol=1e-6)


def test_full_fold(fake, tmp_path):
    root, over = fake
    torch.set_num_threads(4)
    p = run_and_save("things_eeg2", 1, 0, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over)
    r = load_json(p)
    assert 1 not in r["meta"]["train_subjects"]
    for proto in ("avg", "rep"):
        z = r["zero_shot"][proto]
        assert {"cos", "csls", "bank", "csls_centered", "procrustes_mnn", "bank_50"} <= set(z)
        assert all(0 <= v["top1"] <= v["top5"] <= 1 for v in z.values())
    ft = [x for x in r["curve"] if x["method"] == "finetune"]
    assert {x["k"] for x in ft} == {5, 25, 100}
    assert sum(x["k"] == 5 for x in ft) == 2 and sum(x["k"] == 100 for x in ft) == 1
    assert {x["method"] for x in r["curve"]} == {"finetune", "ridge", "knn"}
    assert [x["k"] for x in r["oracle"]] == [25, 16540]
    assert {x["k"] for x in r["scratch"]} == {100, 16540}
    assert r["baseline"]["target"] == "final" and r["baseline"]["scratch"][0]["k"] == 16540
    c = r["controls"]["by_k"]["25"]
    assert {"true", "shuffled", "wrong_person"} <= set(c) and c["wrong_person_n"] == 25
    assert set(r["reading"]) == {"new", "new_adapted"}
    assert {"L12", "final"} <= set(r["reading"]["new"]["rsa"])
    assert r["occlusion"]["new"]["only_window"] and "without_channel" in r["occlusion"]["new"]


def test_report_on_two_people(fake, tmp_path):
    from src.stats.bench import long_table, load_results, paired, report
    from src.viz.bench_figures import all_figures

    root, over = fake
    torch.set_num_threads(4)
    for s in (1, 2):
        run_and_save("things_eeg2", s, 0, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over)
    res = load_results(tmp_path, "things_eeg2", quick=True)
    df = long_table(res)
    assert set(df.subject) == {1, 2} and {"new", "old"} == set(df.target)
    n = report(tmp_path, tmp_path / "paper", datasets=("things_eeg2",), quick=True)
    assert n["things_eeg2"]["n_people"] == 2
    all_figures(tmp_path, tmp_path / "paper", datasets=("things_eeg2",), quick=True)
    assert (tmp_path / "paper" / "figures" / "fig_calibration_curves.pdf").exists()
    assert (tmp_path / "paper" / "tables" / "budget_things_eeg2.tex").exists()
    import pandas as pd
    r = paired(pd.Series([0.2, 0.3, 0.4], index=[1, 2, 3]), pd.Series([0.1, 0.2, 0.5], index=[1, 2, 3]))
    assert r["n"] == 3 and r["better"] == 2 and r["worse"] == 1 and abs(r["diff"] - 100 / 30) < 1e-6


def test_posthoc_blanks_only_the_window():
    from src.bench_posthoc import blank_window

    x = np.ones((2, 3, 10), dtype=np.float32)
    y = blank_window(x, np.arange(10) / 100.0, 20, 40)
    assert y[..., 2:4].sum() == 0 and y[..., :2].all() and y[..., 4:].all() and x.all()


def test_posthoc_person_reaches_the_report(fake, tmp_path):
    from src.bench_posthoc import run_person
    from src.stats.bench import load_posthoc, report, window_table
    from src.viz.bench_figures import all_figures

    root, over = fake
    torch.set_num_threads(4)
    for s in (1, 2):
        run_and_save("things_eeg2", s, 0, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over)
        run_person("things_eeg2", s, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over, long_k=[100, "all"])
    ph = load_posthoc(tmp_path, "things_eeg2", quick=True)
    assert [x["k"] for x in ph[0]["scratch_long"]] == [100, 16540]
    w = window_table(ph)
    assert {"new", "new_adapted", "old"} == set(w.model) and {"rep", "avg"} == set(w.protocol)
    report(tmp_path, tmp_path / "paper", datasets=("things_eeg2",), quick=True)
    all_figures(tmp_path, tmp_path / "paper", datasets=("things_eeg2",), quick=True)
    assert (tmp_path / "paper" / "tables" / "tests_posthoc_things_eeg2.csv").exists()
    assert (tmp_path / "paper" / "figures" / "fig_time_windows.pdf").exists()


def test_contexts_are_nested_and_from_training_images(fake, tmp_path):
    root, over = fake
    f = BenchFold("things_eeg2", 1, 3, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over)
    f.setup()
    assert set(f.context(25, 0)) <= set(f.context(100, 0))
    assert not np.array_equal(f.context(25, 0), f.context(25, 1))
    assert np.array_equal(f.context(25, 0), f.context(25, 0))
    assert f.pimg.max() < 16540 and f.gal_img.min() >= 16540
    other = BenchFold("things_eeg2", 1, 4, tmp_path, quick=True, device=torch.device("cpu"), config_overrides=over)
    other.setup()
    assert not np.array_equal(f.context(25, 0), other.context(25, 0))
