"""A small synthetic dataset in the unified format, with a learnable EEG<->image link
and subject-specific channel mixing, so the whole pipeline can be tested on CPU."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.unified import N_TEST_IMAGES, N_TRAIN_IMAGES, SubjectData, save_subject

CH_NAMES16 = ["Fp1", "Fz", "F3", "FC1", "Cz", "C3", "T7", "T8", "CP1", "Pz", "P3", "P4", "PO3", "POz", "O1", "O2"]


def make_fake(root: Path, dataset: str = "fake", n_subjects: int = 4, dim: int = 32, n_channels: int = 16,
              n_times: int = 80, reps: int = 2, snr: float = 1.0, seed: int = 0, test_reps: int = 20) -> dict:
    rng = np.random.default_rng(seed)
    n_img = N_TRAIN_IMAGES + N_TEST_IMAGES
    # concept-structured "CLIP" vectors: images of a concept are close
    n_conc = N_TRAIN_IMAGES // 10 + N_TEST_IMAGES
    conc_vec = rng.standard_normal((n_conc, dim))
    conc_id = np.concatenate([np.arange(N_TRAIN_IMAGES) // 10, N_TRAIN_IMAGES // 10 + np.arange(N_TEST_IMAGES)])
    clip = conc_vec[conc_id] + 0.5 * rng.standard_normal((n_img, dim))
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    W = rng.standard_normal((dim, n_channels * n_times)) / np.sqrt(dim)       # shared brain response
    cache = root / "eeg" / dataset
    times = np.arange(n_times) / 100.0
    for s in range(1, n_subjects + 1):
        M = np.eye(n_channels) + 0.4 * rng.standard_normal((n_channels, n_channels))   # subject "head"
        def resp(idx):
            x = (clip[idx] @ W).reshape(len(idx), n_channels, n_times)
            return np.einsum("cd,ndt->nct", M, x)
        tr_img = np.repeat(np.arange(N_TRAIN_IMAGES), reps)
        tr = snr * resp(tr_img) + rng.standard_normal((len(tr_img), n_channels, n_times))
        te_img = N_TRAIN_IMAGES + np.arange(N_TEST_IMAGES)
        tt_img = np.repeat(te_img, test_reps)
        tt = snr * resp(tt_img) + rng.standard_normal((len(tt_img), n_channels, n_times))
        te = tt.reshape(N_TEST_IMAGES, test_reps, n_channels, n_times).mean(1)
        save_subject(cache, SubjectData(s, tr.astype(np.float32), tr_img, te.astype(np.float32), te_img,
                                        CH_NAMES16[:n_channels], times, 100.0, {"n_train_reps": reps},
                                        tt.astype(np.float32), tt_img))
    (root / "clip").mkdir(parents=True, exist_ok=True)
    np.save(root / "clip" / f"{dataset}.npy", clip.astype(np.float16))
    imgs = [{"idx": i, "file": f"img_{i}.jpg", "concept": str(conc_id[i]),
             "split": "train" if i < N_TRAIN_IMAGES else "test"} for i in range(n_img)]
    with open(cache / "images.json", "w") as f:
        json.dump({"root": str(root / "images"), "images": imgs}, f)
    return {"dataset": {"name": dataset, "cache_dir": str(cache), "subjects": list(range(1, n_subjects + 1)),
                        "heldout_subjects": [1], "channels": "all"},
            "clip": {"cache_dir": str(root / "clip"), "dim": dim}}
