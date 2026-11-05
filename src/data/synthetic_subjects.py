"""Synthetic subjects: new "people" made from real ones by a fixed random
channel mixing (cap/head variability), latency shift, channel gain and noise.
Parameters are drawn once per synthetic subject and shared by all its trials."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SynthParams:
    mix: np.ndarray      # [C, C]
    shift: int           # samples
    gain: np.ndarray     # [C, 1]
    noise_std: float
    seed: int


def draw_params(n_channels: int, rng: np.random.Generator, mix_std: float = 0.1,
                max_shift: int = 3, gain_low: float = 0.8, gain_high: float = 1.2,
                noise_std: float = 0.1) -> SynthParams:
    mix = np.eye(n_channels) + mix_std * rng.standard_normal((n_channels, n_channels))
    return SynthParams(mix.astype(np.float32), int(rng.integers(-max_shift, max_shift + 1)),
                       rng.uniform(gain_low, gain_high, size=(n_channels, 1)).astype(np.float32),
                       float(noise_std), int(rng.integers(1 << 31)))


def apply(eeg: np.ndarray, p: SynthParams, trial_ids: np.ndarray | None = None) -> np.ndarray:
    """eeg [N, C, T] -> transformed copy (float32).

    Noise is seeded by (subject seed, trial id) so a trial always gets the same
    noise however the data are batched."""
    x = np.einsum("cd,ndt->nct", p.mix, eeg.astype(np.float32))
    if p.shift:
        x = np.roll(x, p.shift, axis=-1)
        # zero the wrapped-around samples instead of leaking the window end into its start
        if p.shift > 0:
            x[..., :p.shift] = 0
        else:
            x[..., p.shift:] = 0
    x = p.gain * x
    if p.noise_std > 0:
        ids = np.arange(len(x)) if trial_ids is None else np.asarray(trial_ids)
        for i, tid in enumerate(ids):
            r = np.random.default_rng((p.seed, int(tid)))
            x[i] += p.noise_std * r.standard_normal(x.shape[1:]).astype(np.float32)
    return x


def apply_to_average(x_avg: np.ndarray, p: SynthParams, n_reps: np.ndarray) -> np.ndarray:
    """Same transform applied to rep-averaged EEG [U, C, T]. Mixing, shift and gain are
    linear, so they commute with averaging; the per-trial noise of std s averaged over
    n repetitions has std s / sqrt(n). Equivalent in distribution to `apply` + average,
    and vectorised."""
    q = SynthParams(p.mix, p.shift, p.gain, 0.0, p.seed)
    x = apply(x_avg, q)
    if p.noise_std > 0:
        rng = np.random.default_rng((p.seed, 0))
        x += (p.noise_std / np.sqrt(np.asarray(n_reps, dtype=np.float32)))[:, None, None] * \
            rng.standard_normal(x.shape).astype(np.float32)
    return x


def make_synthetic_set(n_channels: int, n: int, seed: int, cfg: dict) -> list[SynthParams]:
    rng = np.random.default_rng(seed)
    return [draw_params(n_channels, rng, **cfg) for _ in range(n)]
