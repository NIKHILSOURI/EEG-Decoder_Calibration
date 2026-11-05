"""Alljoined-1.6M (Xu et al. 2025) -> unified format.

Source: HF Alljoined/Alljoined-1.6M, preprocessed_eeg/sub-XX/
  preprocessed_eeg_{training,test}_flat.npy: pickled dict(preprocessed_eeg_data [N, 32, 250],
      ch_names, times) at 250 Hz, 0..1 s, MVNN-whitened, sessions concatenated.
  experiment_metadata_categories.parquet: one row per presented stimulus with `partition`
      (stim_train / stim_test / oddball) and `dropped`. Rows of each flat array are the
      non-dropped rows of that partition, in file order (see preprocessing.py upstream).
Images are the THINGS-EEG2 set: image_path ends in {global index:05d}.jpg.

Usage: python -m src.data.alljoined [--subjects 1 2 ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from src.data.unified import (N_TEST_IMAGES, N_TRAIN_IMAGES, SubjectData, average_by_image,
                              eeg_channel_index, is_converted, save_subject)
from src.utils import ROOT, load_config, log, safe_load_pickled


def image_index(paths: pd.Series) -> np.ndarray:
    return paths.str[-9:-4].astype(int).to_numpy()


def resample_crop(x: np.ndarray, times: np.ndarray, sfreq_in: float, sfreq_out: float,
                  tmin: float, tmax: float) -> tuple[np.ndarray, np.ndarray]:
    from fractions import Fraction
    fr = Fraction(sfreq_out / sfreq_in).limit_denominator(100)
    # padtype="line": extrapolate at the epoch edges instead of zero-padding, which
    # would distort the first samples after stimulus onset
    y = resample_poly(x, fr.numerator, fr.denominator, axis=-1, padtype="line").astype(np.float32)
    t = times[0] + np.arange(y.shape[-1]) / sfreq_out
    keep = (t >= tmin - 1e-9) & (t < tmax - 1e-9)
    return y[..., keep], t[keep]


def convert_subject(raw_dir: Path, sub: int, sfreq_out: float, tmin: float, tmax: float) -> SubjectData:
    d = raw_dir / "preprocessed_eeg" / f"sub-{sub:02d}"
    md = pd.read_parquet(d / "experiment_metadata_categories.parquet")
    out = {}
    for split, part, fname in [("train", "stim_train", "preprocessed_eeg_training_flat.npy"),
                               ("test", "stim_test", "preprocessed_eeg_test_flat.npy")]:
        obj = safe_load_pickled(d / fname)
        keep = eeg_channel_index(list(obj["ch_names"]))
        x = np.asarray(obj["preprocessed_eeg_data"], dtype=np.float32)[:, keep]
        times = np.asarray(obj["times"], dtype=np.float64)
        if len(times) != x.shape[-1]:          # sub-08 of the release: 301 times, 250 samples
            raise ValueError(f"sub-{sub:02d} {split}: {len(times)} time points vs {x.shape[-1]} samples")
        rows = md[(md["partition"] == part) & (~md["dropped"].astype(bool))]
        if len(rows) != len(x):
            raise ValueError(f"sub-{sub:02d} {split}: {len(x)} epochs vs {len(rows)} metadata rows")
        img = image_index(rows["image_path"])
        sfreq_in = round(1.0 / float(np.median(np.diff(times))), 3)
        x, t = resample_crop(x, times, sfreq_in, sfreq_out, tmin, tmax)
        out[split] = (x, img, t, [obj["ch_names"][i] for i in keep], sfreq_in)
        del obj
    x_tr, img_tr, t, ch, sf_in = out["train"]
    x_te, img_te, _, ch_te, _ = out["test"]
    assert ch == ch_te
    assert img_tr.min() >= 0 and img_tr.max() < N_TRAIN_IMAGES
    assert img_te.min() >= N_TRAIN_IMAGES and len(np.unique(img_te)) == N_TEST_IMAGES
    test_eeg, test_img = average_by_image(x_te, img_te)
    reps_te = np.bincount(img_te - N_TRAIN_IMAGES)
    log(f"sub-{sub:02d}: train {x_tr.shape} ({len(np.unique(img_tr))} images) test {test_eeg.shape} "
        f"reps/test-image {reps_te.min()}-{reps_te.max()} ch={len(ch)} {sf_in:.0f}->{sfreq_out:.0f} Hz "
        f"t=[{t[0]:.3f},{t[-1]:.3f}] absmax={np.abs(x_tr).max():.1f}")
    return SubjectData(sub, x_tr, img_tr, test_eeg, test_img, ch, t, sfreq_out,
                       meta={"n_test_reps_min": int(reps_te.min()), "source": "HF Alljoined-1.6M"},
                       test_trials_eeg=x_te, test_trials_img=img_te)


def write_image_index(raw_dir: Path, image_dir: Path, out: Path) -> None:
    g = pd.read_parquet(raw_dir / "preprocessed_eeg" / "experiment_metadata_categories.parquet")
    g = g[g["partition"].isin(["stim_train", "stim_test"])]
    rel = {p.name: p.relative_to(image_dir).as_posix() for p in image_dir.rglob("*.jpg")}
    rows = []
    for _, r in g.iterrows():
        idx = int(r["fname"][:5])
        rows.append({"idx": idx, "file": rel.get(r["fname"], r["fname"]), "concept": r["category_name"],
                     "split": "train" if r["partition"] == "stim_train" else "test"})
    rows.sort(key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(N_TRAIN_IMAGES + N_TEST_IMAGES))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "images.json", "w") as fh:
        json.dump({"root": str(image_dir), "images": rows}, fh)
    log(f"images.json: {len(rows)} images, {sum(r['file'] != Path(r['file']).name for r in rows)} located")


def main() -> None:
    cfg = load_config("configs/alljoined.yaml")["dataset"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=cfg["subjects"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    raw, cache = ROOT / cfg["raw_dir"], ROOT / cfg["cache_dir"]
    write_image_index(raw, ROOT / cfg["image_dir"], cache)
    for s in a.subjects:
        if is_converted(cache, s) and not a.force:
            log(f"sub-{s:02d} already converted")
            continue
        save_subject(cache, convert_subject(raw, s, cfg["sfreq"], cfg["tmin"], cfg["tmax"]))


if __name__ == "__main__":
    main()
