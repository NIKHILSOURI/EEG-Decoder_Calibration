"""Attention analysis (6.5): does the query attend to context images that are
semantically close (CLIP cosine) to its true image?"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr


@torch.no_grad()
def attention_semantics(model, ctx_e, ctx_v, q_e, q_v, device, n_examples: int = 4) -> dict:
    model.eval()
    _, attn = model(ctx_e[None].to(device), ctx_v[None].to(device), q_e[None].to(device), return_attn=True)
    k = len(ctx_e)
    a = attn[0].mean(0)[k:, :k].float().cpu().numpy()                 # [Q, k] head-averaged
    sem = (q_v @ ctx_v.t()).numpy()                                    # [Q, k]
    rhos = [spearmanr(a[i], sem[i]).statistic for i in range(len(a))]
    top = a.argmax(1)
    top_sem = sem[np.arange(len(a)), top]
    rand_sem = sem.mean(1)
    ex = [{"query": int(i), "top_ctx": np.argsort(-a[i])[:5].tolist(),
           "top_attn": np.sort(a[i])[::-1][:5].round(4).tolist()} for i in range(min(n_examples, len(a)))]
    return {"spearman_attn_vs_sem_mean": float(np.nanmean(rhos)),
            "top_attended_sem": float(top_sem.mean()), "mean_ctx_sem": float(rand_sem.mean()),
            "examples": ex}
