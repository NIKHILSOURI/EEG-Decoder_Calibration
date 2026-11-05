"""Per-subject spatial adapter (baseline B7): a copy of the encoder whose spatial
convolution alone is trainable (initialised from the shared weights)."""
from __future__ import annotations

import copy

from src.models.eeg_encoder import EEGEncoder


def make_adapter(enc: EEGEncoder) -> EEGEncoder:
    a = copy.deepcopy(enc)
    for p in a.parameters():
        p.requires_grad_(False)
    for p in a.spatial.parameters():
        p.requires_grad_(True)
    return a


def make_finetune(enc: EEGEncoder) -> EEGEncoder:
    a = copy.deepcopy(enc)
    for p in a.parameters():
        p.requires_grad_(True)
    return a
