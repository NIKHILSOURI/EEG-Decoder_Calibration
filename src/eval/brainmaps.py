"""Time- and electrode-resolved analysis (E6).

Inputs are channel-normalised EEG, so zeroing a sample sets it to the training
mean of that channel ("uninformative"), not to an extreme value.
"""
from __future__ import annotations

import numpy as np

from src.data.unified import electrode_group


def time_mask(x: np.ndarray, times: np.ndarray, t0_ms: float, t1_ms: float) -> np.ndarray:
    """Keep samples with t0 <= t < t1 (ms); zero all others."""
    t = np.asarray(times) * 1000.0
    keep = (t >= t0_ms - 1e-6) & (t < t1_ms - 1e-6)
    out = np.zeros_like(x)
    out[..., keep] = x[..., keep]
    return out


def channel_groups(ch_names: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(ch_names):
        groups.setdefault(electrode_group(n), []).append(i)
    return groups


def occlude(x: np.ndarray, channels: list[int]) -> np.ndarray:
    out = np.array(x, copy=True)
    out[:, channels] = 0
    return out
