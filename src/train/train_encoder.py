"""Contrastive EEG->CLIP encoder training on a set of subjects.

Samples are (subject, image) pairs. Each time a pair is drawn its EEG is the
average of a random non-empty subset of that image's repetitions (augmentation;
the full average is what the encoder sees at test time)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.data.unified import ChannelNorm, SubjectData, group_by_image
from src.models.eeg_encoder import EEGEncoder, clip_contrastive_loss, encode_array
from src.utils import log


class RepTable:
    """All repetitions of the allowed images for several subjects, in RAM (float16)."""

    def __init__(self, subjects: list[SubjectData], allowed_img: np.ndarray | None):
        eeg, rows, imgs, max_r = [], [], [], 1
        offset = 0
        for sd in subjects:
            uniq, groups = group_by_image(np.asarray(sd.train_img))
            keep = np.ones(len(uniq), bool) if allowed_img is None else np.isin(uniq, allowed_img)
            sel = [g for g, k in zip(groups, keep) if k]
            flat = np.concatenate(sel)
            eeg.append(np.asarray(sd.train_eeg[np.sort(flat)], dtype=np.float16))
            remap = np.empty(flat.max() + 1, dtype=np.int64)
            remap[np.sort(flat)] = np.arange(len(flat)) + offset
            rows += [remap[g] for g in sel]
            imgs.append(uniq[keep])
            max_r = max(max_r, max(len(g) for g in sel))
            offset += len(flat)
        self.eeg = torch.from_numpy(np.concatenate(eeg))           # [Ntot, C, T]
        self.img = np.concatenate(imgs)                            # [P] image of each pair
        self.rows = torch.full((len(rows), max_r), -1, dtype=torch.long)
        for i, r in enumerate(rows):
            self.rows[i, :len(r)] = torch.as_tensor(r)
        self.n_reps = (self.rows >= 0).sum(1)

    def __len__(self) -> int:
        return len(self.img)

    def batch(self, pair_idx: torch.Tensor, gen: torch.Generator | None, augment: bool) -> torch.Tensor:
        rows = self.rows[pair_idx]                                  # [B, R]
        valid = rows >= 0
        if augment:
            keep = torch.rand(rows.shape, generator=gen) < 0.7
            keep &= valid
            # guarantee at least one repetition per sample
            first = torch.argmax(valid.int() * torch.rand(rows.shape, generator=gen), 1)
            keep[torch.arange(len(rows)), first] = True
        else:
            keep = valid
        x = self.eeg[rows.clamp(min=0)].float()                     # [B, R, C, T]
        w = keep.float()[..., None, None]
        return (x * w).sum(1) / w.sum(1)


def train_encoder(subjects: list[SubjectData], clip: torch.Tensor, norm: ChannelNorm, cfg: dict,
                  seed: int, device, allowed_img: np.ndarray | None = None,
                  epochs: int | None = None, val_frac: float = 0.03, verbose: bool = True) -> tuple[EEGEncoder, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    table = RepTable(subjects, allowed_img)
    n = len(table)
    perm = torch.randperm(n, generator=gen)
    n_val = max(1, int(val_frac * n)) if n > 50 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    C, T = subjects[0].n_channels, subjects[0].n_times
    enc = EEGEncoder(C, T, clip.shape[1], **cfg).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"] if epochs is None else epochs
    bs = min(cfg["batch_size"], len(tr_idx))
    steps_per_epoch = max(1, len(tr_idx) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * steps_per_epoch,
                                                pct_start=0.1)
    mean = torch.as_tensor(norm.mean, device=device)
    std = torch.as_tensor(norm.std, device=device)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    clip_dev = clip.to(device)
    hist = []
    for ep in range(epochs):
        enc.train()
        order = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
        tot = 0.0
        for s in range(steps_per_epoch):
            pi = order[s * bs:(s + 1) * bs]
            x = (table.batch(pi, gen, cfg.get("rep_subset_aug", True)).to(device) - mean) / std
            v = clip_dev[torch.as_tensor(table.img[pi.numpy()], device=device)]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = clip_contrastive_loss(enc(x).float(), v, enc.logit_scale)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        rec = {"epoch": ep + 1, "train_loss": tot / steps_per_epoch}
        if n_val:
            rec.update(_val(enc, table, val_idx, clip_dev, mean, std, device))
        hist.append(rec)
        if verbose and (ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == epochs):
            log(f"encoder ep {ep + 1}/{epochs} " + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"))
    return enc.eval(), {"history": hist, "n_pairs": n, "n_val": n_val}


@torch.no_grad()
def _val(enc, table, val_idx, clip_dev, mean, std, device, n_way: int = 200) -> dict:
    """Retrieval of validation pairs among themselves (chunks of n_way, distinct images)."""
    x = (table.batch(val_idx, None, False).to(device) - mean) / std
    e = encode_array(enc, x, device)
    v = clip_dev[torch.as_tensor(table.img[val_idx.numpy()], device=device)].cpu()
    accs = []
    for s in range(0, len(e) - n_way + 1, n_way):
        sim = e[s:s + n_way] @ v[s:s + n_way].t()
        accs.append((sim.argmax(1) == torch.arange(len(sim))).float().mean().item())
    return {"val_top1_chunk": float(np.mean(accs)) if accs else float("nan")}


def average_images(sd: SubjectData, img_subset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw (un-normalised) rep-averaged training EEG of one subject.
    Returns (x [U, C, T] float32, image ids [U] sorted, repetitions per image [U])."""
    uniq, groups = group_by_image(np.asarray(sd.train_img))
    if img_subset is not None:
        keep = np.isin(uniq, img_subset)
        uniq, groups = uniq[keep], [g for g, k in zip(groups, keep) if k]
    x = np.empty((len(uniq), sd.n_channels, sd.n_times), dtype=np.float32)
    for i, g in enumerate(groups):
        x[i] = np.asarray(sd.train_eeg[np.sort(g)], dtype=np.float32).mean(0)
    return x, uniq, np.array([len(g) for g in groups])


@torch.no_grad()
def embed_images(enc: EEGEncoder, sd: SubjectData, norm: ChannelNorm, device,
                 img_subset: np.ndarray | None = None) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Rep-averaged training-image embeddings of one subject.
    Returns (emb [U, D], image ids [U], averaged normalised EEG [U, C, T] float16)."""
    x, uniq, _ = average_images(sd, img_subset)
    x = norm(x)
    return encode_array(enc, x, device), uniq, x.astype(np.float16)


@torch.no_grad()
def embed_test(enc: EEGEncoder, sd: SubjectData, norm: ChannelNorm, device) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    x = norm(np.asarray(sd.test_eeg, dtype=np.float32))
    return encode_array(enc, x, device), np.asarray(sd.test_img), x.astype(np.float16)
