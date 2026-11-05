"""Paper figures for the calibration benchmark. Every function writes one PDF and one PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stats.bench import NAMES, STIM_SECONDS, control_table, curve_table, load_posthoc, load_results, long_table, occlusion_table, person_scores, posthoc_long, reading_table, window_table

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METHOD = {"finetune": ("#2a78d6", "Fine-tune (ours)"), "scratch": ("#eb6834", "From scratch, own data only"),
          "ridge": ("#1baf7a", "Ridge on embedding"), "zero_shot": ("#52514e", "No calibration")}
PROTO = {"rep": "Realistic test (4 repetitions per query)", "avg": "Averaged test (all repetitions)"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6})


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def calibration_curves(data: dict[str, tuple[pd.DataFrame, int]], out: Path) -> None:
    """Accuracy against recording budget: one row per test protocol, one column per dataset."""
    fig, axes = plt.subplots(2, len(data), figsize=(3.5 * len(data), 5.0), squeeze=False)
    for j, (ds, (df, reps)) in enumerate(data.items()):
        c = curve_table(df[(df.scoring == "cos") & (df.target == "new")], reps)
        c = c[c.metric == "top1"]
        ks = sorted(k for k in c[c.method == "finetune"].k.unique())
        for i, proto in enumerate(("rep", "avg")):
            ax = axes[i][j]
            g = c[c.protocol == proto]
            z = g[g.method == "zero_shot"].iloc[0]
            ax.axhline(z["mean"], color=METHOD["zero_shot"][0], ls="--", lw=1.1, label=METHOD["zero_shot"][1])
            ax.axhspan(z.ci_lo, z.ci_hi, color=METHOD["zero_shot"][0], alpha=0.08, lw=0)
            for m, marker in (("ridge", "s"), ("scratch", "^"), ("finetune", "o")):
                s = g[(g.method == m) & (g.k.isin(ks))].sort_values("k")
                if not len(s):
                    continue
                col, lab = METHOD[m]
                ax.plot(s.k, s["mean"], color=col, marker=marker, ms=4, mec="white", mew=0.6, label=lab)
                ax.fill_between(s.k, s.ci_lo, s.ci_hi, color=col, alpha=0.15, lw=0)
            long = g[g.method == "scratch_long"].sort_values("k")
            col = METHOD["scratch"][0]
            for r in long[long.k.isin(ks)].itertuples():
                ax.plot([r.k], [r.mean], ls="none", marker="^", ms=5, mfc="white", mec=col, mew=1.1, label="From scratch, 5x the steps")
            for r in long[~long.k.isin(ks)].itertuples():
                ax.axhline(r.mean, color=col, ls=":", lw=1.3, label="From scratch, 5x the steps, all 16,540 images")
            ax.set_xscale("log")
            ticks = [k for k in ks if k in (25, 100, 500, 2000, 5000)]
            ax.set_xticks(ticks, [f"{k}\n{k * reps * STIM_SECONDS / 60:.3g} min" for k in ticks], fontsize=6.5)
            ax.minorticks_off()
            ax.set_ylim(bottom=0)
            ax.set_title(f"{NAMES.get(ds, ds)}: {PROTO[proto]}", fontsize=8, loc="left")
            ax.set_ylabel("200-way top-1 (%)" if j == 0 else "")
            if i == 1:
                ax.set_xlabel("Labelled images from the new person, and stimulus time")
    entries = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(entries.values(), entries.keys(), fontsize=7, loc="lower center", ncol=3)
    _save(fig, out)


def target_comparison(data: dict[str, pd.DataFrame], out: Path) -> None:
    """Each person's accuracy on the old target and the new one, with no calibration."""
    fig, axes = plt.subplots(1, 2 * len(data), figsize=(1.8 * 2 * len(data), 2.8), squeeze=False)
    axes = axes[0]
    n = 0
    for ds, df in data.items():
        for proto in ("rep", "avg"):
            ax = axes[n]
            n += 1
            a = 100 * person_scores(df, "old", "zero_shot", protocol=proto, seeds=[0])
            b = 100 * person_scores(df, "new", "zero_shot", protocol=proto, seeds=[0])
            common = a.index.intersection(b.index)
            for s in common:
                ax.plot([0, 1], [a[s], b[s]], color="#2a78d6" if b[s] > a[s] else "#eb6834", alpha=0.55, lw=1, marker="o", ms=3, mec="white", mew=0.4)
            ax.plot([0, 1], [a[common].mean(), b[common].mean()], color=INK, lw=2.2, marker="o", ms=5, mec="white", mew=0.6, zorder=5)
            ax.text(-0.08, a[common].mean(), f"{a[common].mean():.1f}", ha="right", va="center", fontsize=7)
            ax.text(1.08, b[common].mean(), f"{b[common].mean():.1f}", ha="left", va="center", fontsize=7)
            ax.set_xlim(-0.45, 1.45)
            ax.set_ylim(bottom=0)
            ax.set_xticks([0, 1], ["Old", "New"])
            ax.set_title(f"{NAMES.get(ds, ds)}\n{'Realistic' if proto == 'rep' else 'Averaged'}", fontsize=7.5)
    axes[0].set_ylabel("200-way top-1 (%)")
    fig.tight_layout()
    _save(fig, out)


def person_trajectories(data: dict[str, pd.DataFrame], out: Path) -> None:
    """Gain over no calibration for every person, so a mean cannot hide people who get worse."""
    fig, axes = plt.subplots(1, len(data), figsize=(3.5 * len(data), 2.7), squeeze=False)
    for ax, (ds, df) in zip(axes[0], data.items()):
        ks = sorted(df[(df.method == "finetune") & (df.target == "new")].k.unique())
        zero = 100 * person_scores(df, "new", "zero_shot")
        gains = pd.DataFrame({k: 100 * person_scores(df, k=k) - zero for k in ks})
        for s in gains.index:
            ax.plot(gains.columns, gains.loc[s], color="#2a78d6", alpha=0.35, lw=0.9)
        ax.plot(gains.columns, gains.mean(), color=INK, lw=2, label="Mean")
        ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([k for k in ks if k in (25, 100, 500, 1000, 5000)], [str(k) for k in ks if k in (25, 100, 500, 1000, 5000)])
        ax.minorticks_off()
        ax.set_xlabel("Labelled images")
        ax.set_title(f"{NAMES.get(ds, ds)}, realistic test", fontsize=8, loc="left")
    axes[0][0].set_ylabel("Gain over no calibration (points)")
    fig.tight_layout()
    _save(fig, out)


def reading_profile(results: dict[str, list[dict]], out: Path) -> None:
    """Which image-model layer do the predictions resemble? Pixels on the left, final output on the right."""
    order = ["pixels", "L4", "L8", "L12", "L16", "L20", "L24", "L28", "L32", "final"]
    colors = {"old": ("#eb6834", "Old target"), "new": ("#2a78d6", "New target"), "new_adapted": ("#1baf7a", "New target, fine-tuned")}
    fig, axes = plt.subplots(1, len(results), figsize=(3.5 * len(results), 2.7), squeeze=False)
    for ax, (ds, rs) in zip(axes[0], results.items()):
        t = reading_table(rs)
        t = t[t.kind == "rsa"]
        for model, (col, lab) in colors.items():
            g = t[t.model == model].groupby("space").value
            spaces = [s for s in order if s in g.groups]
            m, sd = g.mean()[spaces], g.std()[spaces] / np.sqrt(g.count()[spaces])
            ax.plot(spaces, m, color=col, marker="o", ms=3.5, mec="white", mew=0.5, label=lab)
            ax.fill_between(spaces, m - 1.96 * sd, m + 1.96 * sd, color=col, alpha=0.15, lw=0)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_ylim(bottom=0)
        ax.set_title(NAMES.get(ds, ds), fontsize=8, loc="left")
        ax.set_xlabel("Reference space (low level to final output)")
    axes[0][0].set_ylabel("Similarity-structure match (Spearman)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def time_windows(posthoc: dict[str, list[dict]], out: Path) -> None:
    """Accuracy lost when one time window is blanked (realistic test). Post hoc, see the analysis plan."""
    colors = {"old": ("#eb6834", "Old target"), "new": ("#2a78d6", "New target"), "new_adapted": ("#1baf7a", "New target, fine-tuned on 1000 images")}
    fig, axes = plt.subplots(1, len(posthoc), figsize=(3.5 * len(posthoc), 2.6), squeeze=False)
    for ax, (ds, ph) in zip(axes[0], posthoc.items()):
        t = window_table(ph)
        t = t[t.protocol == "rep"]
        names = sorted(t.window.unique(), key=lambda s: int(s.split("-")[0]))
        for model, (col, lab) in colors.items():
            g = t[t.model == model].groupby("window").lost
            m, se = 100 * g.mean()[names], 100 * g.std()[names] / np.sqrt(g.count()[names])
            ax.plot(names, m, color=col, marker="o", ms=3.5, mec="white", mew=0.5, label=lab)
            ax.fill_between(names, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=MUTED, ls="--", lw=0.8)
        ax.set_title(f"{NAMES.get(ds, ds)}, realistic test", fontsize=8, loc="left")
        ax.set_xlabel("Time window blanked (ms after onset)")
        ax.tick_params(axis="x", labelsize=6.5)
    axes[0][0].set_ylabel("Top-1 lost (points)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0][0].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=3)
    _save(fig, out)


def topomap(results: dict[str, list[dict]], out: Path) -> None:
    """Accuracy lost when one electrode is removed, new-target encoder with no calibration."""
    import mne

    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 2.5), squeeze=False, gridspec_kw={"wspace": 0.45})
    for ax, (ds, rs) in zip(axes[0], results.items()):
        t = occlusion_table(rs)
        full = t[(t.kind == "full") & (t.model == "new")].set_index("subject").top1
        c = t[(t.kind == "without_channel") & (t.model == "new")].copy()
        c["drop"] = 100 * (c.subject.map(full) - c.top1)
        drops = c.groupby("name")["drop"].mean()
        info = mne.create_info(list(drops.index), 100.0, "eeg")
        info.set_montage(mne.channels.make_standard_montage("standard_1005"), match_case=False, on_missing="ignore")
        lim = max(abs(drops).max(), 1e-3)
        im, _ = mne.viz.plot_topomap(drops.to_numpy(), info, axes=ax, show=False, cmap="RdBu_r", vlim=(-lim, lim), contours=0)
        ax.set_title(NAMES.get(ds, ds), fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="Top-1 lost (points)")
    _save(fig, out)


def controls_figure(results: dict[str, list[dict]], out: Path) -> None:
    keys = [("true", "#2a78d6", "True labels"), ("shuffled", "#eb6834", "Shuffled labels"), ("wrong_person", "#1baf7a", "Another person's context")]
    fig, axes = plt.subplots(1, len(results), figsize=(3.5 * len(results), 2.6), squeeze=False)
    for ax, (ds, rs) in zip(axes[0], results.items()):
        c = control_table(rs)
        c = c[c.protocol == "rep"]
        ks = sorted(c.k.unique())
        for i, (key, col, lab) in enumerate(keys):
            x = np.arange(len(ks)) + (i - 1) * 0.26
            m = [100 * c[c.k == k][key].mean() for k in ks]
            se = [100 * c[c.k == k][key].std() / np.sqrt((c.k == k).sum()) for k in ks]
            ax.bar(x, m, width=0.24, color=col, label=lab, yerr=1.96 * np.array(se), error_kw={"lw": 0.8, "ecolor": MUTED})
        ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
        ax.grid(axis="x", visible=False)
        ax.axhline(0.5, color=MUTED, ls=":", lw=0.8)
        ax.set_title(f"{NAMES.get(ds, ds)}, realistic test", fontsize=8, loc="left")
    axes[0][0].set_ylabel("Top-1 (%)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def all_figures(root: str | Path, out: str | Path, datasets=("things_eeg2", "alljoined"), quick: bool = False) -> None:
    root, fig = Path(root), Path(out) / "figures"
    results = {ds: rs for ds in datasets if (rs := load_results(root, ds, quick))}
    dfs = {ds: long_table(rs) for ds, rs in results.items()}
    posthoc = {ds: ph for ds in results if (ph := load_posthoc(root, ds, quick))}
    calibration_curves({ds: (pd.concat([dfs[ds], posthoc_long(posthoc[ds])], ignore_index=True) if ds in posthoc else dfs[ds], results[ds][0]["meta"]["reps_per_query"]) for ds in results}, fig / "fig_calibration_curves")
    target_comparison(dfs, fig / "fig_target_comparison")
    person_trajectories(dfs, fig / "fig_person_gain")
    reading_profile(results, fig / "fig_reading_profile")
    if posthoc:
        time_windows(posthoc, fig / "fig_time_windows")
    controls_figure(results, fig / "fig_controls")
    try:
        topomap(results, fig / "fig_topomap")
    except (ValueError, RuntimeError) as e:            # fake channel layouts in tests
        print(f"topomap skipped: {e}")
