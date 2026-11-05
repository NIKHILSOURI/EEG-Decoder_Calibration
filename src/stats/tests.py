"""Subject-level statistics: seed-averaged scores per held-out subject, Wilcoxon
signed-rank (ours vs each baseline), Holm-Bonferroni across all comparisons within a
dataset, rank-biserial effect size, bootstrap 95% CIs and seed variability."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.utils import load_json


def load_results(result_dir: str | Path, dataset: str, include_quick: bool = False) -> list[dict]:
    pat = str(Path(result_dir) / f"{dataset}_sub-*_seed*.json")
    files = [f for f in sorted(glob.glob(pat)) if include_quick or not f.endswith("_quick.json")]
    return [load_json(f) for f in files]


def protocol_block(r: dict, protocol: str | None) -> dict:
    """The main/label_free results of one protocol (None = the run's primary protocol)."""
    if protocol is None or protocol == r["meta"].get("primary_protocol", "avg"):
        return {"main": r["main"], "label_free": r["label_free"]}
    return r["secondary"][protocol]


def main_table(results: list[dict], protocol: str | None = None) -> pd.DataFrame:
    rows = []
    for r0 in results:
        s, seed = r0["meta"]["subject"], r0["meta"]["seed"]
        r = protocol_block(r0, protocol)
        for m, byk in r["main"].items():
            for k, v in byk.items():
                rows.append({"method": m, "k": int(k), "subject": s, "seed": seed, "top1": v["top1"], "top5": v["top5"]})
        ks = sorted({int(k) for byk in r["main"].values() for k in byk})
        for m, v in r["label_free"].items():
            for k in ks:   # k-independent: replicate so curves can be drawn
                rows.append({"method": m, "k": k, "subject": s, "seed": seed, "top1": v["top1"], "top5": v["top5"]})
    return pd.DataFrame(rows)


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    d = x - y
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def bootstrap_ci(x: np.ndarray, n: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summarise(df: pd.DataFrame, metric: str = "top1") -> pd.DataFrame:
    """Mean, bootstrap CI over subjects and mean seed-std per (method, k)."""
    subj = df.groupby(["method", "k", "subject"])[metric].mean().reset_index()
    seed_sd = df.groupby(["method", "k", "subject"])[metric].std().groupby(["method", "k"]).mean()
    out = []
    for (m, k), g in subj.groupby(["method", "k"]):
        x = g[metric].to_numpy()
        lo, hi = bootstrap_ci(x)
        out.append({"method": m, "k": k, "n_subjects": len(x), "mean": x.mean(), "ci_lo": lo, "ci_hi": hi,
                    "seed_sd": seed_sd.get((m, k), np.nan)})
    return pd.DataFrame(out)


def compare(df: pd.DataFrame, ours: str = "icl", metric: str = "top1") -> pd.DataFrame:
    subj = df.groupby(["method", "k", "subject"])[metric].mean().unstack("subject")
    rows = []
    for k in sorted(df.k.unique()):
        if (ours, k) not in subj.index:
            continue
        a = subj.loc[(ours, k)]
        for m in sorted(df.method.unique()):
            if m == ours or (m, k) not in subj.index:
                continue
            b = subj.loc[(m, k)]
            common = a.dropna().index.intersection(b.dropna().index)
            x, y = a[common].to_numpy(), b[common].to_numpy()
            if len(x) < 2:
                continue
            p = 1.0 if np.allclose(x, y) else float(wilcoxon(x, y).pvalue)
            rows.append({"k": k, "baseline": m, "n": len(x), "ours_mean": x.mean(), "base_mean": y.mean(),
                         "diff": x.mean() - y.mean(), "p": p, "r_rb": rank_biserial(x, y)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].to_numpy())
    return out


def to_latex(summary: pd.DataFrame, comp: pd.DataFrame, ks=(0, 5, 10, 25, 50, 100, 200), ours: str = "icl") -> str:
    """Methods x k table of mean top-1 (%); daggers mark Holm-significant differences to ours."""
    sig = {(r.baseline, r.k): r.p_holm < 0.05 for r in comp.itertuples()} if len(comp) else {}
    piv = summary.pivot(index="method", columns="k", values="mean")
    ks = [k for k in ks if k in piv.columns]
    lines = ["\\begin{tabular}{l" + "r" * len(ks) + "}", "\\toprule",
             "Method & " + " & ".join(f"$k={k}$" for k in ks) + " \\\\", "\\midrule"]
    for m in piv.index:
        cells = []
        for k in ks:
            v = piv.loc[m, k]
            s = "--" if np.isnan(v) else f"{100 * v:.1f}"
            if sig.get((m, k)):
                s += "$^\\dagger$"
            if m == ours:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(m.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)
