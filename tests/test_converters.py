"""Converters on fake raw files that mimic the real layouts exactly. The EEG value of
every trial encodes its image index, so any row/label misalignment is caught."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from src.data import alljoined, things_eeg2
from src.data.unified import N_TEST_IMAGES, N_TRAIN_IMAGES


def test_things_eeg2_convert(tmp_path):
    C, T, R = 3, 100, 4                                                 # last row is a trigger line, like the real release
    times = np.round(np.arange(-20, 80) / 100, 2)
    tr = np.zeros((N_TRAIN_IMAGES, R, C, T), np.float32) + np.arange(N_TRAIN_IMAGES, dtype=np.float32)[:, None, None, None]
    te = np.zeros((N_TEST_IMAGES, 80, C, T), np.float32) + np.arange(N_TEST_IMAGES, dtype=np.float32)[:, None, None, None]
    te[:, :, :, :] += np.linspace(-1, 1, 80)[None, :, None, None]       # averages back to the image index
    tr[:, :, 2], te[:, :, 2] = 1e6, 1e6
    d = tmp_path / "sub-01" / "sub-01"                                  # nested like a zip with a top folder
    d.mkdir(parents=True)
    np.save(d / "preprocessed_eeg_training.npy", {"preprocessed_eeg_data": tr, "ch_names": ["Oz", "Pz", "stim"], "times": times})
    np.save(d / "preprocessed_eeg_test.npy", {"preprocessed_eeg_data": te, "ch_names": ["Oz", "Pz", "stim"], "times": times})
    sd = things_eeg2.convert_subject(tmp_path, 1, 0.0, 0.8)
    C = 2                                                               # 'stim' dropped
    assert sd.ch_names == ["Oz", "Pz"] and np.abs(sd.train_eeg).max() < 1e6 and np.abs(sd.test_trials_eeg).max() < 1e6
    assert sd.train_eeg.shape == (N_TRAIN_IMAGES * R, C, 80) and sd.test_eeg.shape == (N_TEST_IMAGES, C, 80)
    assert sd.times[0] == 0.0 and abs(sd.times[-1] - 0.79) < 1e-9 and sd.sfreq == 100
    np.testing.assert_allclose(sd.train_eeg[:, 0, 0], sd.train_img)
    np.testing.assert_allclose(sd.test_eeg[:, 0, 0], sd.test_img - N_TRAIN_IMAGES, atol=1e-4)
    assert sd.train_img[:5].tolist() == [0, 0, 0, 0, 1]
    assert sd.test_trials_eeg.shape == (N_TEST_IMAGES * 80, C, 80)
    np.testing.assert_allclose(sd.test_trials_eeg[:, 1, 5].reshape(200, 80).mean(1), np.arange(200), atol=1e-4)
    assert sd.test_trials_img[:81].tolist() == [N_TRAIN_IMAGES] * 80 + [N_TRAIN_IMAGES + 1]


def test_things_image_index(tmp_path):
    md = {"train_img_files": [f"c{i // 10}_{i % 10}.jpg" for i in range(N_TRAIN_IMAGES)],
          "train_img_concepts": [f"{i // 10:05d}_c{i // 10}" for i in range(N_TRAIN_IMAGES)],
          "test_img_files": [f"t{j}.jpg" for j in range(N_TEST_IMAGES)],
          "test_img_concepts": [f"{j:05d}_t{j}" for j in range(N_TEST_IMAGES)]}
    np.save(tmp_path / "image_metadata.npy", md)
    things_eeg2.write_image_index(tmp_path, tmp_path / "out")
    import json
    rows = json.load(open(tmp_path / "out" / "images.json"))["images"]
    assert rows[0]["file"] == "training_images/00000_c0/c0_0.jpg"
    assert rows[N_TRAIN_IMAGES]["file"] == "test_images/00000_t0/t0.jpg" and rows[N_TRAIN_IMAGES]["split"] == "test"


def test_alljoined_convert(tmp_path):
    rng = np.random.default_rng(0)
    train_imgs = rng.choice(N_TRAIN_IMAGES, size=300, replace=False)
    rows = []
    for sess in (1, 2):
        for img in range(N_TRAIN_IMAGES, N_TRAIN_IMAGES + N_TEST_IMAGES):
            rows.append(("stim_test", img, sess, False))
        rows.append(("oddball", 99999, sess, True))
        for img in train_imgs:
            rows.append(("stim_train", int(img), sess, bool(rng.random() < 0.05)))
    md = pd.DataFrame({"partition": [r[0] for r in rows],
                       "image_path": [f"/srv/x/repr_eeg2/images/{r[1]:05d}.jpg" for r in rows],
                       "session": [r[2] for r in rows], "dropped": [r[3] for r in rows]})
    # a dropped test trial (one image keeps a single repetition)
    md.loc[md.index[(md.partition == "stim_test")][0], "dropped"] = True
    d = tmp_path / "preprocessed_eeg" / "sub-01"
    d.mkdir(parents=True)
    md.to_parquet(d / "experiment_metadata_categories.parquet")
    times = np.arange(250) / 250
    for part, fname in [("stim_train", "preprocessed_eeg_training_flat.npy"), ("stim_test", "preprocessed_eeg_test_flat.npy")]:
        keep = md[(md.partition == part) & (~md.dropped)]
        ids = keep.image_path.str[-9:-4].astype(int).to_numpy().astype(np.float64)
        x = np.zeros((len(keep), 3, 250)) + ids[:, None, None]
        with open(d / fname, "wb") as f:
            x = np.concatenate([x, np.full((len(x), 1, 250), 1e6)], 1)
            pickle.dump({"preprocessed_eeg_data": x, "ch_names": ["Oz", "Pz", "Cz", "Status"], "times": times}, f)
    sd = alljoined.convert_subject(tmp_path, 1, 100, 0.0, 0.8)
    assert sd.ch_names == ["Oz", "Pz", "Cz"] and np.abs(sd.test_trials_eeg).max() < 1e6
    assert sd.train_eeg.shape[1:] == (3, 80) and sd.test_eeg.shape == (N_TEST_IMAGES, 3, 80)
    assert len(sd.train_eeg) == int(((md.partition == "stim_train") & ~md.dropped).sum())
    np.testing.assert_allclose(sd.train_eeg[:, 0, 40], sd.train_img, rtol=1e-4)     # rows match labels
    np.testing.assert_allclose(sd.train_eeg[:, 0, 0], sd.train_img, rtol=1e-3)      # no zero-padding edge artifact
    np.testing.assert_allclose(sd.test_eeg[:, 0, 40], sd.test_img, rtol=1e-4)
    assert sd.test_img.tolist() == list(range(N_TRAIN_IMAGES, N_TRAIN_IMAGES + N_TEST_IMAGES))
    np.testing.assert_allclose(sd.test_trials_eeg[:, 0, 40], sd.test_trials_img, rtol=1e-4)
    assert len(sd.test_trials_img) == int(((md.partition == "stim_test") & ~md.dropped).sum())
    # a time axis that does not match the samples (as in the released sub-08) is refused
    with open(d / "preprocessed_eeg_test_flat.npy", "rb") as f:
        obj = pickle.load(f)
    obj["times"] = np.arange(-50, 251) / 250
    with open(d / "preprocessed_eeg_test_flat.npy", "wb") as f:
        pickle.dump(obj, f)
    import pytest
    with pytest.raises(ValueError, match="time points"):
        alljoined.convert_subject(tmp_path, 1, 100, 0.0, 0.8)
