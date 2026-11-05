"""In-context decoder: reads k labelled (EEG, image) pairs of one person plus query
EEG trials and predicts each query's CLIP image embedding. No weights change at test time.

Tokens:  ctx_i = W_e e_i + W_v v_i + type_ctx      qry_j = W_e e_j + W_r r_j + type_qry
Mask:    context tokens attend to all context tokens (an unordered set, no positions);
         each query attends to all context tokens and itself, never to other queries,
         so several queries share one forward pass without seeing each other.
Readout: with ridge_readout=True, r_j is the closed-form identity-prior ridge prediction
         from the same context (no gradients, alpha by leave-one-out) and
         v_hat_j = normalise(r_j + head(h_j)): the transformer learns an in-context
         refinement of closed-form calibration. With ridge_readout=False ("pure ICL"),
         r_j = e_j. The head starts at zero, so at initialisation the model equals ridge
         (or the zero-shot encoder for pure ICL / k < 2).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.ridge import batched_ridge


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_ratio * d, d))
        self.drop = nn.Dropout(dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, allow: torch.Tensor, return_attn: bool = False):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.n_heads, d // self.n_heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))           # [B, H, L, dh]
        attn = None
        if return_attn:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
            s = s.masked_fill(~allow, float("-inf"))
            attn = s.softmax(-1)
            h = attn @ v
        else:
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=allow,
                                               dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(h.transpose(1, 2).reshape(B, L, d)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, attn


def build_mask(k: int, n_q: int, device) -> torch.Tensor:
    """allow[i, j] = True if token i may attend to token j. Shape [k+Q, k+Q]."""
    L = k + n_q
    allow = torch.zeros(L, L, dtype=torch.bool, device=device)
    allow[:, :k] = True                        # everyone sees the context
    idx = torch.arange(k, L, device=device)
    allow[idx, idx] = True                     # queries see themselves
    allow[:k, k:] = False                      # context never sees queries
    return allow


class ICLDecoder(nn.Module):
    def __init__(self, emb_dim: int = 1024, d_model: int = 256, n_layers: int = 6, n_heads: int = 8,
                 mlp_ratio: int = 4, dropout: float = 0.1, causal: bool = False, ridge_readout: bool = True,
                 ridge_alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), **_):
        super().__init__()
        self.emb_dim, self.causal = emb_dim, causal
        self.ridge_readout, self.ridge_alphas = ridge_readout, tuple(ridge_alphas)
        self.w_e = nn.Linear(emb_dim, d_model)
        self.w_v = nn.Linear(emb_dim, d_model)
        self.w_r = nn.Linear(emb_dim, d_model)
        self.type_ctx = nn.Parameter(torch.zeros(d_model))
        self.type_qry = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.type_ctx, std=0.02)
        nn.init.normal_(self.type_qry, std=0.02)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, emb_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.in_scale = math.sqrt(emb_dim)    # unit-norm inputs -> ~unit per-dimension scale

    def forward(self, ctx_e: torch.Tensor, ctx_v: torch.Tensor, q_e: torch.Tensor,
                return_attn: bool = False):
        """ctx_e, ctx_v: [B, k, D] (k may be 0); q_e: [B, Q, D] -> v_hat [B, Q, D] (unit norm)."""
        B, k, _ = ctx_e.shape
        Q = q_e.shape[1]
        s = self.in_scale
        if self.ridge_readout and k >= 3:
            base = batched_ridge(ctx_e.float(), ctx_v.float(), q_e.float(), self.ridge_alphas)
        else:
            base = q_e
        ctx = self.w_e(ctx_e * s) + self.w_v(ctx_v * s) + self.type_ctx
        qry = self.w_e(q_e * s) + self.w_r(base * s) + self.type_qry
        x = torch.cat([ctx, qry], 1)
        allow = build_mask(k, Q, x.device)
        if self.causal and k > 0:
            allow[:k, :k] = torch.tril(torch.ones(k, k, dtype=torch.bool, device=x.device))
        attn = None
        for i, blk in enumerate(self.blocks):
            x, a = blk(x, allow, return_attn and i == len(self.blocks) - 1)
            attn = a if a is not None else attn
        h = self.ln_f(x[:, k:])
        v_hat = F.normalize(base + self.head(h), dim=-1)
        return (v_hat, attn) if return_attn else v_hat


def icl_loss(v_hat: torch.Tensor, v_true: torch.Tensor, temperature: float, cos_weight: float) -> torch.Tensor:
    """InfoNCE of predictions against the batch of true query vectors (in-batch
    negatives; repeated images count as positives), plus a cosine regression term."""
    # always 32-bit, see clip_contrastive_loss
    with torch.autocast(v_hat.device.type, enabled=False):
        p = v_hat.float().reshape(-1, v_hat.shape[-1])
        t = F.normalize(v_true.float().reshape(-1, v_true.shape[-1]), dim=-1)
        logits = p @ t.t() / temperature
        same = (t @ t.t()) > 0.9999
        target = same.float() / same.float().sum(1, keepdim=True)
        nce = torch.sum(-target * F.log_softmax(logits, 1), 1).mean()
        cos = (1 - (p * t).sum(-1)).mean()
        return nce + cos_weight * cos
