"""Meta-training of the in-context decoder on episodes from training subjects."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from src.data.episodes import Bank, EpisodeSampler
from src.data.unified import concept_of
from src.eval.retrieval import topk_accuracy
from src.models.icl_transformer import ICLDecoder, icl_loss
from src.utils import log


def make_val_set(bank: Bank, clip: torch.Tensor, k: int, n_way: int = 200, seed: int = 0):
    """Fixed validation episode on one bank: n_way query images (distinct concepts)
    and k context images from other concepts."""
    rng = np.random.default_rng(seed)
    conc = concept_of(bank.img)
    _, first = np.unique(conc, return_index=True)            # one image per concept
    q = rng.choice(first, size=min(n_way, len(first)), replace=False)
    pool = np.flatnonzero(~np.isin(conc, conc[q]))
    c = rng.choice(pool, size=min(k, len(pool)), replace=False)
    return bank.emb[c][None], clip[bank.img[c]][None], bank.emb[q][None], clip[bank.img[q]]


@torch.no_grad()
def evaluate_val(model: ICLDecoder, val_sets, device) -> float:
    model.eval()
    accs = []
    for ce, cv, qe, gal in val_sets:
        v = model(ce.to(device), cv.to(device), qe.to(device))[0].float().cpu()
        accs.append(topk_accuracy(v, gal, np.arange(len(gal)), (1,))["top1"])
    return float(np.mean(accs))


class RandomRotations:
    """Random orthogonal maps of the embedding space, applied jointly to EEG embeddings
    and CLIP targets of a batch. The in-context task (map e -> v given examples) is
    unchanged, but the absolute positions of the training images' CLIP vectors are
    scrambled, so the decoder cannot memorise them and has to read the context.
    A pool of QR rotations is combined with a fresh signed permutation each call."""

    def __init__(self, dim: int, device, seed: int, pool: int = 16):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.R = torch.stack([torch.linalg.qr(torch.randn(dim, dim, generator=g))[0] for _ in range(pool)]).to(device)
        self.g, self.dim, self.device = g, dim, device

    def __call__(self, *xs: torch.Tensor):
        i = int(torch.randint(len(self.R), (1,), generator=self.g))
        perm = torch.randperm(self.dim, generator=self.g).to(self.device)
        sign = (torch.randint(0, 2, (self.dim,), generator=self.g) * 2 - 1).to(self.device, torch.float32)
        return tuple((x @ self.R[i])[..., perm] * sign for x in xs)


def train_icl(sampler: EpisodeSampler, cfg: dict, device, val_sets=None, steps: int | None = None,
              verbose: bool = True, seed: int = 0) -> tuple[ICLDecoder, dict]:
    torch.manual_seed(seed)
    emb_dim = sampler.clip.shape[1]
    p_rot = cfg.get("rotation_aug", 0.0)
    rot = RandomRotations(emb_dim, device, seed) if p_rot > 0 else None
    rot_gen = torch.Generator().manual_seed(seed + 1)
    model = ICLDecoder(emb_dim=emb_dim, **cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["steps"] if steps is None else steps
    warm = min(cfg["warmup"], max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, hist, run = -1.0, None, [], 0.0
    if val_sets:
        # step 0 = the untrained model, which equals the zero-shot encoder (zero-initialised
        # head); checkpoint selection can therefore never end up below zero-shot on validation
        best = evaluate_val(model, val_sets, device)
        best_state = copy.deepcopy(model.state_dict())
        hist.append({"step": 0, "val_top1": best})
        if verbose:
            log(f"icl step=0 (zero-shot) val_top1={best:.4f}")
    for step in range(1, steps + 1):
        model.train()
        ce, cv, qe, qv, k = sampler.sample(cfg["episodes_per_batch"], device=device)
        if rot is not None and torch.rand(1, generator=rot_gen).item() < p_rot:
            ce, cv, qe, qv = rot(ce, cv, qe, qv)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            v_hat = model(ce, cv, qe)
        loss = icl_loss(v_hat.float(), qv, cfg["temperature"], cfg["cos_loss_weight"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % cfg["val_every"] == 0 or step == steps:
            rec = {"step": step, "loss": run}
            if val_sets:
                rec["val_top1"] = evaluate_val(model, val_sets, device)
                if rec["val_top1"] > best:
                    best, best_state = rec["val_top1"], copy.deepcopy(model.state_dict())
            hist.append(rec)
            if verbose:
                log("icl " + " ".join(f"{a}={b:.4f}" if isinstance(b, float) else f"{a}={b}" for a, b in rec.items()))
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), {"history": hist, "best_val_top1": best}


@torch.no_grad()
def icl_predict(model: ICLDecoder, ctx_e: torch.Tensor, ctx_v: torch.Tensor, q_e: torch.Tensor, device,
                chunk: int = 256) -> torch.Tensor:
    """Predict for many queries with one shared context. ctx_*: [k, D], q_e: [N, D] -> [N, D]."""
    model.eval()
    ce, cv = ctx_e[None].to(device), ctx_v[None].to(device)
    out = [model(ce, cv, q_e[s:s + chunk][None].to(device))[0].float().cpu() for s in range(0, len(q_e), chunk)]
    return torch.cat(out)
