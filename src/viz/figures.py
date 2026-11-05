"""Paper figures from result JSONs. Every function writes one PDF (and PNG) and returns its path."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stats.tests import summarise

LABELS = {"zero_shot": "Zero-shot", "csls": "CSLS", "csls_centered": "Center+CSLS", "procrustes_mnn": "Procrustes-MNN",
          "knn": "kNN", "ridge": "Ridge (id-prior)", "ridge_plain": "Ridge (plain)", "finetune": "Full fine-tune",
          "adapter": "Adapter", "icl": "ICL (ours)", "icl_synth0": "ICL no synth", "icl_synth3": "ICL synth 1:3",
          "icl_insample": "ICL in-sample banks"}
COLORS = {"zero_shot": "#7f7f7f", "csls": "#bcbd22", "csls_centered": "#c5b0d5", "procrustes_mnn": "#9467bd",
          "knn": "#17becf", "ridge": "#1f77b4", "ridge_plain": "#aec7e8", "finetune": "#ff7f0e", "adapter": "#2ca02c",
          "icl": "#d62728", "icl_synth0": "#f7b6d2", "icl_synth3": "#8c564b", "icl_insample": "#e377c2"}


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out.with_suffix(".pdf")


def main_curve(df: pd.DataFrame, out: Path, title: str, methods=None, metric: str = "top1") -> Path:
    s = summarise(df, metric)
    methods = methods or [m for m in LABELS if m in set(s.method) and not m.startswith("icl_")]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ks = sorted(s.k.unique())
    xpos = {k: i for i, k in enumerate(ks)}
    for m in methods:
        g = s[s.method == m].sort_values("k")
        x = [xpos[k] for k in g.k]
        lw = 2.2 if m == "icl" else 1.2
        ax.plot(x, 100 * g["mean"], marker="o", ms=3, lw=lw, color=COLORS.get(m), label=LABELS.get(m, m))
        ax.fill_between(x, 100 * g.ci_lo, 100 * g.ci_hi, color=COLORS.get(m), alpha=0.15, lw=0)
    ax.axhline(100 / 200 if metric == "top1" else 500 / 200, color="k", ls=":", lw=0.8, label="Chance")
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("Calibration trials from the new person (k)")
    ax.set_ylabel(f"200-way {metric} (%)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, out)


def controls_chart(results: list[dict], out: Path, title: str) -> Path:
    keys = ["normal", "C1_shuffled_context", "C2_noise_query", "C3_wrong_subject"]
    names = ["Normal", "Shuffled ctx", "Noise query", "Wrong subject"]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    w = 0.38
    for j, m in enumerate(["icl", "ridge"]):
        vals = np.array([[r["controls"][m][key] for key in keys] for r in results if "controls" in r])
        if not len(vals):
            continue
        mu, sd = 100 * vals.mean(0), 100 * vals.std(0) / np.sqrt(len(vals))
        ax.bar(np.arange(len(keys)) + (j - 0.5) * w, mu, w, yerr=sd, color=COLORS[m], label=LABELS[m], capsize=2)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(keys)), names, fontsize=7)
    ax.set_ylabel("Top-1 (%)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, out)


def time_curve(results: list[dict], out: Path, title: str) -> Path:
    rs = [r for r in results if "brainmaps" in r]
    wins = list(rs[0]["brainmaps"]["time"])
    k = rs[0]["brainmaps"]["k"]
    series = {"zero_shot": "Zero-shot", f"icl_k{k}": f"ICL k={k}", f"ridge_k{k}": f"Ridge k={k}"}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for key, lab in series.items():
        v = np.array([[r["brainmaps"]["time"][w][key] for w in wins] for r in rs]) * 100
        axes[0].errorbar(range(len(wins)), v.mean(0), v.std(0) / np.sqrt(len(v)), marker="o", ms=3, label=lab, capsize=2)
    gain = np.array([[r["brainmaps"]["time"][w][f"icl_k{k}"] - r["brainmaps"]["time"][w]["zero_shot"] for w in wins]
                     for r in rs]) * 100
    axes[1].bar(range(len(wins)), gain.mean(0), yerr=gain.std(0) / np.sqrt(len(gain)), color=COLORS["icl"], capsize=2)
    for ax in axes:
        ax.set_xticks(range(len(wins)), wins, rotation=30, fontsize=7)
        ax.set_xlabel("Window (ms)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Top-1 (%)"); axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_ylabel("ICL gain over zero-shot (pp)")
    fig.suptitle(title, fontsize=9)
    return _save(fig, out)


def topomaps(results: list[dict], out: Path, title: str) -> Path:
    import mne
    rs = [r for r in results if r.get("brainmaps", {}).get("channel_occlusion")]
    if not rs:
        return out
    k = rs[0]["brainmaps"]["k"]
    chans = list(rs[0]["brainmaps"]["channel_occlusion"])
    drops = {}
    for key in ("zero_shot", f"icl_k{k}"):
        d = np.array([[r["brainmaps"]["full"][key] - r["brainmaps"]["channel_occlusion"][c][key] for c in chans]
                      for r in rs]) * 100
        drops[key] = d.mean(0)
    gain = drops[f"icl_k{k}"] - drops["zero_shot"]
    info = mne.create_info(chans, 100.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), match_case=False, on_missing="ignore")
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6))
    lim = max(np.abs(np.concatenate(list(drops.values()))).max(), 1e-3)
    for ax, (vals, lab) in zip(axes, [(drops["zero_shot"], "Zero-shot: drop"), (drops[f"icl_k{k}"], f"ICL k={k}: drop"),
                                      (gain, "ICL-specific drop")]):
        mne.viz.plot_topomap(vals, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-lim, lim), contours=0)
        ax.set_title(lab, fontsize=8)
    fig.suptitle(title + " (accuracy drop when one electrode is removed, pp)", fontsize=8)
    return _save(fig, out)


def forgetting_plot(results: list[dict], out: Path, title: str) -> Path:
    rs = [r for r in results if "forgetting" in r]
    ks = [k for k in rs[0]["forgetting"] if k not in ("old_subjects", "before")]
    fig, ax = plt.subplots(figsize=(3.8, 3))
    for m, mk in [("finetune", "o"), ("adapter", "s"), ("icl", "^")]:
        for k in ks:
            gain = np.mean([r["forgetting"][k][m]["new_subject_top1"] - r["label_free"]["zero_shot"]["top1"] for r in rs])
            drop = np.mean([r["forgetting"][k][m]["old_drop_mean"] for r in rs])
            ax.scatter(100 * drop, 100 * gain, marker=mk, color=COLORS[m], s=40,
                       label=f"{LABELS[m]}" if k == ks[0] else None)
            ax.annotate(f"k={k}", (100 * drop, 100 * gain), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Accuracy lost on old subjects (pp)")
    ax.set_ylabel("Gain on new subject vs zero-shot (pp)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, out)


def synth_ablation(df: pd.DataFrame, out: Path, title: str, ks=(0, 25, 100)) -> Path:
    s = summarise(df)
    variants = [m for m in ("icl_synth0", "icl", "icl_synth3") if m in set(s.method)]
    names = {"icl_synth0": "1:0", "icl": "1:1", "icl_synth3": "1:3"}
    ks = [k for k in ks if k in set(s.k)]
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    w = 0.8 / max(1, len(variants))
    for j, m in enumerate(variants):
        g = s[(s.method == m) & (s.k.isin(ks))].set_index("k").loc[ks]
        ax.bar(np.arange(len(ks)) + j * w - 0.4 + w / 2, 100 * g["mean"], w,
               yerr=[100 * (g["mean"] - g.ci_lo), 100 * (g.ci_hi - g["mean"])], label=f"real:synth {names[m]}", capsize=2)
    ax.set_xticks(range(len(ks)), [f"k={k}" for k in ks])
    ax.set_ylabel("Top-1 (%)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return _save(fig, out)


def retrieval_grid(result: dict, images_json: Path, out: Path, n_rows: int = 4, k: int = 50) -> Path:
    from PIL import Image
    with open(images_json) as f:
        idx = json.load(f)
    root, imgs = Path(idx["root"]), idx["images"]
    test_img = 16540 + np.arange(200)
    from src.stats.tests import protocol_block
    blk = protocol_block(result, "avg")                  # per-query detail exists for the avg protocol
    z, ic = blk["label_free"]["zero_shot"], blk["main"]["icl"][str(k)]
    # queries ICL gets right but zero-shot does not, then the rest
    order = [i for i in range(200) if ic["ranks"][i] == 0 and z["ranks"][i] > 0] + list(range(200))
    rows = list(dict.fromkeys(order))[:n_rows]
    fig, axes = plt.subplots(n_rows * 2, 6, figsize=(6, 2.1 * n_rows))
    for r, q in enumerate(rows):
        for j, (lab, top) in enumerate([("k=0", z["top5_idx"][q]), (f"k={k}", ic["top5_idx"][q])]):
            ax_row = axes[2 * r + j]
            pics = [test_img[q]] + [test_img[t] for t in top]
            for c, (ax, p) in enumerate(zip(ax_row, pics)):
                ax.imshow(Image.open(root / imgs[p]["file"]).convert("RGB").resize((128, 128)))
                ax.set_xticks([]); ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(lab, fontsize=7)
                if c > 0 and top[c - 1] == q:
                    for s in ax.spines.values():
                        s.set_edgecolor("green"); s.set_linewidth(2.5)
    axes[0, 0].set_title("Seen", fontsize=7)
    for c in range(1, 6):
        axes[0, c].set_title(f"Top {c}", fontsize=7)
    return _save(fig, out)
