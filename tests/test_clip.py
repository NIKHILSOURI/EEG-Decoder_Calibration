"""CLIP extraction code path with generated images and a randomly initialised small
model (no weight download): shapes, unit norms, batching, image-identity check."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.features import clip_extract as ce


def _images(root, n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        f = f"c{i}/img_{i}.jpg"
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)).save(root / f)
        rows.append({"idx": i, "file": f})
    return rows


def test_extract_random_model(tmp_path, monkeypatch):
    rows = _images(tmp_path, 37, 0)                       # not a multiple of the batch size
    monkeypatch.setattr(ce, "read_index", lambda ds: (tmp_path, rows))
    feats = ce.extract("things_eeg2", "cpu", model_name="ViT-B-32", pretrained=None)
    assert feats.shape == (37, 512)
    np.testing.assert_allclose(np.linalg.norm(feats, axis=1), 1, atol=1e-4)
    assert np.isfinite(feats).all() and len(np.unique(feats.round(4), axis=0)) == 37
    again = ce.extract("things_eeg2", "cpu", limit=5, model_name="ViT-B-32", pretrained=None)
    assert again.shape == (5, 512)


def test_same_images(tmp_path, monkeypatch):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    ra, rb, rc = _images(a, 10, 0), _images(b, 10, 0), _images(c, 10, 1)
    idx = {"x": (a, ra), "y": (b, rb), "z": (c, rc)}
    monkeypatch.setattr(ce, "read_index", lambda ds: idx[ds])
    assert ce.same_images("x", "y", n=10)
    assert not ce.same_images("x", "z", n=10)
