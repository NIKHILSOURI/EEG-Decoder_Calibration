"""THINGS-EEG2 (Gifford et al. 2022) -> unified format.

Source: OSF anp5v, 63-channel preprocessed release (100 Hz, -200..800 ms, MVNN-whitened).
  preprocessed_eeg_training.npy: dict(preprocessed_eeg_data [16540, 4, 63, 100], ch_names, times)
  preprocessed_eeg_test.npy:     dict(preprocessed_eeg_data [200, 80, 63, 100], ch_names, times)
Images: OSF y63gw, image_metadata.npy gives the file order used by the EEG arrays.

Usage: python -m src.data.things_eeg2 [--subjects 1 2 ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.unified import (N_TEST_IMAGES, N_TRAIN_IMAGES, SubjectData, eeg_channel_index,
                              is_converted, save_subject)
from src.utils import ROOT, load_config, log, safe_load_pickled


def _find(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def crop(data: np.ndarray, times: np.ndarray, tmin: float, tmax: float) -> tuple[np.ndarray, np.ndarray]:
    keep = (times >= tmin - 1e-9) & (times < tmax - 1e-9)
    return data[..., keep], times[keep]


def convert_subject(raw_dir: Path, sub: int, tmin: float, tmax: float) -> SubjectData:
    sdir = raw_dir / f"sub-{sub:02d}"
    tr = safe_load_pickled(_find(sdir, "preprocessed_eeg_training.npy"))
    te = safe_load_pickled(_find(sdir, "preprocessed_eeg_test.npy"))
    x_tr = np.asarray(tr["preprocessed_eeg_data"], dtype=np.float32)   # [16540, R, C, T]
    x_te = np.asarray(te["preprocessed_eeg_data"], dtype=np.float32)   # [200, 80, C, T]
    times = np.asarray(tr["times"], dtype=np.float64)
    ch = list(tr["ch_names"])
    assert x_tr.shape[0] == N_TRAIN_IMAGES, x_tr.shape
    assert x_te.shape[0] == N_TEST_IMAGES, x_te.shape
    assert list(te["ch_names"]) == ch
    keep = eeg_channel_index(ch)                                        # drop the 'stim' row
    ch = [ch[i] for i in keep]
    x_tr, x_te = x_tr[:, :, keep], x_te[:, :, keep]
    x_tr, t_kept = crop(x_tr, times, tmin, tmax)
    x_te, _ = crop(x_te, times, tmin, tmax)
    n_rep = x_tr.shape[1]
    train_eeg = x_tr.reshape(-1, *x_tr.shape[2:])                      # image-major
    train_img = np.repeat(np.arange(N_TRAIN_IMAGES), n_rep)
    test_eeg = x_te.mean(1)
    test_img = N_TRAIN_IMAGES + np.arange(N_TEST_IMAGES)
    sfreq = round(1.0 / float(np.median(np.diff(times))), 3)
    log(f"sub-{sub:02d}: train {train_eeg.shape} test {test_eeg.shape} ch={len(ch)} "
        f"sfreq={sfreq:.0f} t=[{t_kept[0]:.3f},{t_kept[-1]:.3f}] absmax={np.abs(train_eeg).max():.1f}")
    return SubjectData(sub, train_eeg, train_img, test_eeg, test_img, ch, t_kept, sfreq,
                       meta={"n_train_reps": int(n_rep), "n_test_reps": int(x_te.shape[1]),
                             "source": "OSF anp5v 63-channel"},
                       test_trials_eeg=x_te.reshape(-1, *x_te.shape[2:]),
                       test_trials_img=np.repeat(test_img, x_te.shape[1]))


def write_image_index(image_dir: Path, out: Path) -> None:
    """images.json: global index -> relative image file, concept name, split."""
    md = safe_load_pickled(_find(image_dir, "image_metadata.npy"))
    rows = []
    for i, (f, c) in enumerate(zip(md["train_img_files"], md["train_img_concepts"])):
        rows.append({"idx": i, "file": f"training_images/{c}/{f}", "concept": c, "split": "train"})
    for j, (f, c) in enumerate(zip(md["test_img_files"], md["test_img_concepts"])):
        rows.append({"idx": N_TRAIN_IMAGES + j, "file": f"test_images/{c}/{f}", "concept": c, "split": "test"})
    assert len(rows) == N_TRAIN_IMAGES + N_TEST_IMAGES, len(rows)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "images.json", "w") as fh:
        json.dump({"root": str(image_dir), "images": rows}, fh)
    log(f"images.json: {len(rows)} images")


def main() -> None:
    cfg = load_config("configs/things_eeg2.yaml")["dataset"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=cfg["subjects"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    raw, cache = ROOT / cfg["raw_dir"], ROOT / cfg["cache_dir"]
    write_image_index(ROOT / cfg["image_dir"], cache)
    for s in a.subjects:
        if is_converted(cache, s) and not a.force:
            log(f"sub-{s:02d} already converted")
            continue
        save_subject(cache, convert_subject(raw, s, cfg["tmin"], cfg["tmax"]))


if __name__ == "__main__":
    main()
