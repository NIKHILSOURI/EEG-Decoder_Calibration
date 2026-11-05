"""Dataset-agnostic subject format, fold construction and leakage-safe normalisation.

On disk, every dataset is stored as
    {cache_dir}/images.json            list of 16,740 images: idx, file, concept, split
    {cache_dir}/sub-XX/train_eeg.npy   [N, C, T] float16, single repetitions
    {cache_dir}/sub-XX/train_img.npy   [N] int32, global image index (0..16539)
    {cache_dir}/sub-XX/test_eeg.npy    [200, C, T] float16, averaged over repetitions
    {cache_dir}/sub-XX/test_img.npy    [200] int32, global image index (16540..16739)
    {cache_dir}/sub-XX/test_trials_eeg.npy [M, C, T] float16, single test repetitions
    {cache_dir}/sub-XX/test_trials_img.npy [M] int32
    {cache_dir}/sub-XX/meta.json       ch_names, times, sfreq, n_reps

Training images: 1,654 concepts x 10 images, concept = idx // 10.
Test images: 200 concepts x 1 image, disjoint from training concepts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.utils import ROOT

N_TRAIN_IMAGES = 16540
N_TEST_IMAGES = 200
IMAGES_PER_CONCEPT = 10

# The 17 occipital/parietal channels of the standard THINGS-EEG2 benchmark.
POSTERIOR17 = ["Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "P1", "P5", "PO7",
               "PO3", "POz", "PO4", "PO8", "P6", "P2"]

# Non-EEG rows some releases keep in the channel axis (THINGS-EEG2 ships a trigger line).
NON_EEG = {"stim", "sti", "trigger", "status", "eog", "heog", "veog", "ecg"}


def eeg_channel_index(ch_names: list[str]) -> list[int]:
    """Indices of real EEG electrodes, dropping trigger/status/EOG rows."""
    return [i for i, c in enumerate(ch_names) if c.strip().lower() not in NON_EEG]

# Electrode groups for occlusion maps (assigned by 10-20 name prefix).
GROUPS = {
    "frontal": ("Fp", "AF", "F"),
    "central": ("FC", "C"),
    "temporal_L": (), "temporal_R": (),
    "parietal": ("CP", "P"),
    "occipital": ("PO", "O", "I"),
}


def electrode_group(name: str) -> str:
    n = name.strip()
    if n.startswith(("T", "FT", "TP")):
        digits = "".join(ch for ch in n if ch.isdigit())
        return "temporal_L" if digits and int(digits) % 2 == 1 else "temporal_R"
    for g in ("occipital", "parietal", "central", "frontal"):   # longest prefixes first
        if n.startswith(GROUPS[g]):
            # "FC"/"CP" must not be swallowed by "F"/"C"
            if g == "frontal" and n.startswith("FC"):
                continue
            if g == "central" and n.startswith("CP"):
                continue
            return g
    return "other"


def concept_of(img_idx: np.ndarray) -> np.ndarray:
    """Concept id for global image indices (train: idx//10, test: 1654+i)."""
    img_idx = np.asarray(img_idx)
    n_train_concepts = N_TRAIN_IMAGES // IMAGES_PER_CONCEPT
    return np.where(img_idx < N_TRAIN_IMAGES, img_idx // IMAGES_PER_CONCEPT,
                    n_train_concepts + (img_idx - N_TRAIN_IMAGES))


@dataclass
class SubjectData:
    subject: int
    train_eeg: np.ndarray          # [N, C, T]
    train_img: np.ndarray          # [N]
    test_eeg: np.ndarray           # [200, C, T]
    test_img: np.ndarray           # [200]
    ch_names: list[str]
    times: np.ndarray
    sfreq: float
    meta: dict = field(default_factory=dict)
    test_trials_eeg: np.ndarray | None = None   # [M, C, T] single test repetitions
    test_trials_img: np.ndarray | None = None   # [M]

    @property
    def n_channels(self) -> int:
        return self.train_eeg.shape[1]

    @property
    def n_times(self) -> int:
        return self.train_eeg.shape[2]


def subject_dir(cache_dir: str | Path, sub: int) -> Path:
    p = Path(cache_dir)
    if not p.is_absolute():
        p = ROOT / p
    return p / f"sub-{sub:02d}"


def save_subject(cache_dir: str | Path, sd: SubjectData) -> None:
    d = subject_dir(cache_dir, sd.subject)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "train_eeg.npy", sd.train_eeg.astype(np.float16))
    np.save(d / "train_img.npy", sd.train_img.astype(np.int32))
    np.save(d / "test_eeg.npy", sd.test_eeg.astype(np.float16))
    np.save(d / "test_img.npy", sd.test_img.astype(np.int32))
    if sd.test_trials_eeg is not None:
        np.save(d / "test_trials_eeg.npy", sd.test_trials_eeg.astype(np.float16))
        np.save(d / "test_trials_img.npy", sd.test_trials_img.astype(np.int32))
    meta = dict(sd.meta, ch_names=list(sd.ch_names), times=[float(t) for t in sd.times],
                sfreq=float(sd.sfreq))
    with open(d / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)


def load_subject(cache_dir: str | Path, sub: int, channels: str | list[str] = "all",
                 mmap: bool = True) -> SubjectData:
    d = subject_dir(cache_dir, sub)
    with open(d / "meta.json") as f:
        meta = json.load(f)
    mode = "r" if mmap else None
    tr = np.load(d / "train_eeg.npy", mmap_mode=mode)
    te = np.load(d / "test_eeg.npy", mmap_mode=mode)
    has_trials = (d / "test_trials_eeg.npy").exists()
    tt = np.load(d / "test_trials_eeg.npy", mmap_mode=mode) if has_trials else None
    ch = meta["ch_names"]
    if channels != "all":
        names = POSTERIOR17 if channels == "posterior17" else list(channels)
        idx = [ch.index(n) for n in names]
        tr, te, ch = tr[:, idx], te[:, idx], names
        tt = tt[:, idx] if has_trials else None
    return SubjectData(sub, tr, np.load(d / "train_img.npy"), te, np.load(d / "test_img.npy"),
                       ch, np.asarray(meta["times"]), meta["sfreq"], meta, tt,
                       np.load(d / "test_trials_img.npy") if has_trials else None)


def is_converted(cache_dir: str | Path, sub: int) -> bool:
    return (subject_dir(cache_dir, sub) / "meta.json").exists()


# ---------------------------------------------------------------- repetition handling
def group_by_image(img: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Unique image ids and, for each, the row indices of its repetitions."""
    order = np.argsort(img, kind="stable")
    uniq, starts = np.unique(img[order], return_index=True)
    return uniq, np.split(order, starts[1:])


def average_by_image(eeg: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average repetitions of each image. Returns (eeg_avg [U,C,T] float32, image ids [U])."""
    uniq, rows = group_by_image(img)
    out = np.empty((len(uniq),) + eeg.shape[1:], dtype=np.float32)
    for i, r in enumerate(rows):
        out[i] = eeg[r].astype(np.float32).mean(0)
    return out, uniq


def rep_queries(trials: np.ndarray, img: np.ndarray, r: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Test queries that average r repetitions each (the "rep" protocol): for every image
    its repetitions are shuffled (fixed seed) and split into floor(n/r) disjoint groups.
    Returns (x [Nq, C, T] float32, image id per query [Nq])."""
    rng = np.random.default_rng((seed, 31337))
    uniq, groups = group_by_image(np.asarray(img))
    xs, ids = [], []
    for u, g in zip(uniq, groups):
        g = rng.permutation(g)
        for j in range(len(g) // r):
            rows = np.sort(g[j * r:(j + 1) * r])
            xs.append(np.asarray(trials[rows], dtype=np.float32).mean(0))
            ids.append(u)
    return np.stack(xs), np.asarray(ids)


# ---------------------------------------------------------------- normalisation
@dataclass
class ChannelNorm:
    mean: np.ndarray   # [C, 1]
    std: np.ndarray    # [C, 1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float32) - self.mean) / self.std).astype(np.float32)


def fit_channel_norm(subjects: list[SubjectData], max_trials: int = 20000,
                     seed: int = 0) -> ChannelNorm:
    """Per-channel mean/std from the *training split of training subjects only*.
    Applied unchanged to the held-out subject, so no held-out data is used."""
    rng = np.random.default_rng(seed)
    chunks = []
    per = max(1, max_trials // len(subjects))
    for s in subjects:
        idx = np.sort(rng.choice(len(s.train_eeg), size=min(per, len(s.train_eeg)), replace=False))
        chunks.append(np.asarray(s.train_eeg[idx], dtype=np.float32))
    x = np.concatenate(chunks)                       # [n, C, T]
    mean = x.mean(axis=(0, 2))[:, None]
    std = x.std(axis=(0, 2))[:, None] + 1e-6
    return ChannelNorm(mean.astype(np.float32), std.astype(np.float32))


# ---------------------------------------------------------------- concept split
def concept_split(seed: int, frac_a: float) -> tuple[np.ndarray, np.ndarray]:
    """Split the 1,654 training concepts into A (encoder) and B (ICL episodes)."""
    n = N_TRAIN_IMAGES // IMAGES_PER_CONCEPT
    perm = np.random.default_rng(10_000 + seed).permutation(n)
    n_a = int(round(frac_a * n))
    return np.sort(perm[:n_a]), np.sort(perm[n_a:])


def images_of_concepts(concepts: np.ndarray) -> np.ndarray:
    return (concepts[:, None] * IMAGES_PER_CONCEPT + np.arange(IMAGES_PER_CONCEPT)).ravel()
