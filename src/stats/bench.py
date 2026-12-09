"""Statistics and tables for the calibration benchmark, following results/bench/ANALYSIS_PLAN.md
(paper Section 3.5; Tables 1-3 and the numbers in Section 4).

One person is the unit of analysis: seeds and context draws are averaged within a person before any test.
Writes CSV and LaTeX tables plus numbers.json to the output folder.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from src.stats.tests import bootstrap_ci, holm, rank_biserial
from src.utils import load_json, save_json

STIM_SECONDS = 0.2          # both datasets: 100 ms on, 100 ms off
NAMES = {"things_eeg2": "THINGS-EEG2", "alljoined": "Alljoined-1.6M"}
LOOKED_AT = {"things_eeg2": [1, 10]}   # guided the choice of layer and settings (see the analysis plan)
UNTOUCHED = {"things_eeg2": [6, 7, 8, 9]}


def load_results(root: str | Path, dataset: str, quick: bool = False) -> list[dict]:
    files = sorted(glob.glob(str(Path(root) / dataset / f"{dataset}_sub-*_seed*.json")))
    return [load_json(f) for f in files if quick or not f.endswith("_quick.json")]


def long_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        base = {"subject": r["meta"]["subject"], "seed": r["meta"]["seed"]}

        def add(target, method, k, draw, scores):
            for proto, by_scoring in scores.items():
                for scoring, v in by_scoring.items():
                    rows.append({**base, "target": target, "method": method, "scoring": scoring, "protocol": proto, "k": k,
                                 "draw": draw, "top1": v["top1"], "top5": v["top5"], "mean_rank": v["mean_rank"]})

        add("new", "zero_shot", 0, 0, r["zero_shot"])
        for x in r["curve"]:
            add("new", x["method"], x["k"], x["draw"], x["scores"])
        for x in r.get("scratch", []):
            add("new", "scratch", x["k"], 0, x["scores"])
        if "baseline" in r:
            add("old", "zero_shot", 0, 0, r["baseline"]["zero_shot"])
            for x in r["baseline"]["curve"]:
                add("old", x["method"], x["k"], x["draw"], x["scores"])
            for x in r["baseline"]["scratch"]:
                add("old", "scratch", x["k"], 0, x["scores"])
    return pd.DataFrame(rows)


def load_posthoc(root: str | Path, dataset: str, quick: bool = False) -> list[dict]:
    files = sorted(glob.glob(str(Path(root) / "posthoc" / f"{dataset}_sub-*.json")))
    return [load_json(f) for f in files if quick or not f.endswith("_quick.json")]


def posthoc_long(posthoc: list[dict]) -> pd.DataFrame:
    """The long from-scratch runs in the same shape as long_table, as method scratch_long."""
    rows = [{"subject": r["subject"], "seed": 0, "target": "new", "method": "scratch_long", "scoring": scoring, "protocol": proto, "k": x["k"],
             "draw": 0, "top1": v["top1"], "top5": v["top5"], "mean_rank": v["mean_rank"]}
            for r in posthoc for x in r["scratch_long"] for proto, by_scoring in x["scores"].items() for scoring, v in by_scoring.items()]
    return pd.DataFrame(rows)


def window_table(posthoc: list[dict]) -> pd.DataFrame:
    rows = [{"subject": r["subject"], "model": model, "protocol": proto, "window": w, "full": e["full"], "without": v, "lost": e["full"] - v}
            for r in posthoc for model, b in r["without_window"].items() for proto, e in b.items() for w, v in e["without"].items()]
    return pd.DataFrame(rows)


def load_onerep(root: str | Path, dataset: str, quick: bool = False) -> list[dict]:
    files = sorted(glob.glob(str(Path(root) / "posthoc_onerep" / f"{dataset}_sub-*.json")))
    return [load_json(f) for f in files if quick or not f.endswith("_quick.json")]


def onerep_table(onerep: list[dict]) -> pd.DataFrame:
    """Post hoc: one-repetition queries (and the 4-repetition and averaged tests again) at k = 0, 200, 1000, 5000, seed 0, draw 0."""
    return pd.DataFrame([{"subject": r["subject"], "k": int(k), "test": t, **v} for r in onerep for k, by in r["scores"].items() for t, v in by.items()])


def onerep_tests(onerep: list[dict]) -> pd.DataFrame:
    t = onerep_table(onerep)
    rows = []
    for test in ("one", "rep"):
        g = t[t.test == test].pivot(index="subject", columns="k", values="top1")
        for k in [c for c in g.columns if c != 0]:
            rows.append({"family": "P5_one_rep", "test": test, "k": k, "label": "fine-tune vs no calibration", **paired(g[k], g[0])})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy()) if len(out) else []
    return out


def load_sessions(root: str | Path, dataset: str, quick: bool = False) -> list[dict]:
    files = sorted(glob.glob(str(Path(root) / "posthoc_sessions" / f"{dataset}_sub-*.json")))
    return [load_json(f) for f in files if quick or not f.endswith("_quick.json")]


def sessions_table(sess: list[dict]) -> pd.DataFrame:
    """Post hoc: 4-repetition queries from the late sessions; fine-tuning on early- or late-session repetitions of the same images."""
    rows = []
    for r in sess:
        cs = r["cross_session"]
        rows.append({"subject": r["subject"], "k": 0, "calibration": "none", "top1": cs["none"]["top1"], "n_queries": cs["n_queries"]})
        for k, v in cs["by_k"].items():
            for c in ("early", "late"):
                rows.append({"subject": r["subject"], "k": int(k), "calibration": c, "top1": v[c]["top1"], "n_images": v["n_images"]})
    return pd.DataFrame(rows)


def session_tests(sess: list[dict]) -> pd.DataFrame:
    t = sessions_table(sess)
    none = t[t.calibration == "none"].set_index("subject").top1
    rows = []
    for k in sorted(t[t.k > 0].k.unique()):
        g = t[t.k == k].pivot(index="subject", columns="calibration", values="top1")
        rows.append({"family": "P6_sessions", "k": k, "label": "early sessions vs no calibration", **paired(g["early"], none)})
        rows.append({"family": "P6_sessions", "k": k, "label": "late sessions vs no calibration", **paired(g["late"], none)})
        rows.append({"family": "P6_sessions", "k": k, "label": "late vs early sessions", **paired(g["late"], g["early"])})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy()) if len(out) else []
    return out


def neighbour_table(sess: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"subject": r["subject"], "which": w, "top1": v["top1"], "n": v["n"]} for r in sess if "neighbours" in r for w, v in r["neighbours"].items()])


def neighbour_tests(sess: list[dict], chance: float = 1 / 200) -> pd.DataFrame:
    t = neighbour_table(sess)
    rows = []
    for w in ("previous", "next", "own"):
        g = t[t.which == w].set_index("subject").top1
        rows.append({"which": w, **paired(g, pd.Series(chance, index=g.index))})
    return pd.DataFrame(rows)


def load_neighbour_ranks(root: str | Path, dataset: str) -> list[dict]:
    return [load_json(f) for f in sorted(glob.glob(str(Path(root) / "posthoc_neighbours" / f"{dataset}_sub-*.json")))]


def neighbour_rank_table(nr: list[dict]) -> pd.DataFrame:
    """Post hoc, third review: per person and lag, eligibility counts and neighbour vs matched random non-target scores."""
    rows = []
    for r in nr:
        for lag in ("-2", "-1", "1", "2"):
            v = r[lag]
            rows.append({"subject": r["subject"], "lag": int(lag), "n_trials": r["n_trials"], **v["counts"],
                         "eligible_rate": v["n"] / r["n_trials"],
                         **{m: v.get(m, float("nan")) for m in ("nb_pct", "rand_pct", "nb_z", "rand_z", "nb_top1", "rand_top1", "target_cos")},
                         "target_cos_all_pairs": r.get("target_cos_all_pairs", float("nan")),
                         "own_top1": r["own"]["top1"], "own_pct": r["own"]["pct"]})
    return pd.DataFrame(rows)


def neighbour_rank_tests(nr: list[dict]) -> pd.DataFrame:
    """Neighbour percentile against the matched random non-target, paired by person; Holm over the four lags (family P8).
    Percentiles are reported x100 (50 = no preference), like the other paired tests."""
    t = neighbour_rank_table(nr)
    rows = []
    for lag in (-2, -1, 1, 2):
        g = t[t.lag == lag].set_index("subject")
        rows.append({"family": "P8_neighbour_rank", "lag": lag, "label": "neighbour vs matched random non-target percentile",
                     **paired(g.nb_pct, g.rand_pct)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())
    return out


def person_scores(df: pd.DataFrame, target="new", method="finetune", scoring="cos", protocol="rep", k=None,
                  seeds=None, draws=None, subjects=None, metric="top1") -> pd.Series:
    """One number per person: the mean over whichever seeds and draws are kept."""
    q = (df.target == target) & (df.method == method) & (df.scoring == scoring) & (df.protocol == protocol)
    if k is not None:
        q &= df.k == k
    if seeds is not None:
        q &= df.seed.isin(seeds)
    if draws is not None:
        q &= df.draw.isin(draws)
    if subjects is not None:
        q &= df.subject.isin(subjects)
    return df[q].groupby("subject")[metric].mean()


def paired(a: pd.Series, b: pd.Series) -> dict:
    """a vs b, paired by person. Accuracies are returned in percent."""
    common = a.index.intersection(b.index)
    x, y = 100 * a[common].to_numpy(), 100 * b[common].to_numpy()
    d = x - y
    p = 1.0 if len(x) < 2 or np.allclose(d, 0) else float(wilcoxon(x, y).pvalue)
    lo, hi = bootstrap_ci(d) if len(d) > 1 else (float("nan"), float("nan"))
    return {"n": len(x), "mean_a": x.mean(), "mean_b": y.mean(), "diff": d.mean(), "diff_ci_lo": lo, "diff_ci_hi": hi,
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "p": p, "r_rb": rank_biserial(x, y)}


def planned_tests(df: pd.DataFrame, results: list[dict], subjects=None) -> pd.DataFrame:
    """The planned families for one dataset. Holm correction is applied within each family."""
    ks = sorted(df[(df.method == "finetune") & (df.target == "new")].k.unique())
    rows = []

    def add(family, protocol, k, label, a, b):
        rows.append({"family": family, "protocol": protocol, "k": k, "label": label, **paired(a, b)})

    S = dict(subjects=subjects)
    for proto in ("rep", "avg"):
        add("1_target", proto, 0, "new vs old target, no calibration",
            person_scores(df, "new", "zero_shot", protocol=proto, seeds=[0], **S),
            person_scores(df, "old", "zero_shot", protocol=proto, seeds=[0], **S))
        zero = person_scores(df, "new", "zero_shot", protocol=proto, **S)
        for k in ks:
            add("2_budget", proto, k, "fine-tune vs no calibration", person_scores(df, method="finetune", protocol=proto, k=k, **S), zero)
        for k in sorted(df[df.method == "scratch"].k.unique()):
            if k in ks:
                add("3_scratch", proto, k, "fine-tune vs from scratch",
                    person_scores(df, method="finetune", protocol=proto, k=k, seeds=[0], draws=[0], **S),
                    person_scores(df, method="scratch", protocol=proto, k=k, seeds=[0], **S))
        for k in sorted(df[df.method == "ridge"].k.unique()):
            add("4_ridge", proto, k, "fine-tune vs ridge",
                person_scores(df, method="finetune", protocol=proto, k=k, **S),
                person_scores(df, method="ridge", protocol=proto, k=k, **S))
    ctrl = control_table(results, subjects)
    for (proto, k), g in ctrl.groupby(["protocol", "k"]):
        g = g.set_index("subject")
        add("5_controls", proto, k, "true vs shuffled labels", g["true"], g["shuffled"])
        add("5_controls", proto, k, "true vs other person's context", g["true"], g["wrong_person"])
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    return out


def posthoc_tests(df: pd.DataFrame, posthoc: list[dict]) -> pd.DataFrame:
    """Tests added after the first fold (see the analysis plan). Holm within each family; none of these sets the budget."""
    rows = []

    def add(family, protocol, k, label, a, b):
        rows.append({"family": family, "protocol": protocol, "k": k, "label": label, **paired(a, b)})

    long_ks = sorted(df[df.method == "scratch_long"].k.unique())
    top = int(df[df.method == "finetune"].k.max())
    for proto in ("rep", "avg"):
        tuned = person_scores(df, method="finetune", protocol=proto, k=top, seeds=[0], draws=[0])
        for k in long_ks:
            long = person_scores(df, method="scratch_long", protocol=proto, k=k)
            add("P1_long_scratch", proto, k, f"fine-tune at {top} vs long from scratch at k", tuned, long)
            add("P2_more_steps", proto, k, "long from scratch vs planned from scratch", long, person_scores(df, method="scratch", protocol=proto, k=k))
        # more steps lowered from-scratch on Alljoined, so compare with the planned run on all images as well
        add("P1_long_scratch", proto, int(df[df.method == "scratch"].k.max()), f"fine-tune at {top} vs planned from scratch at k", tuned,
            person_scores(df, method="scratch", protocol=proto, k=int(df[df.method == "scratch"].k.max())))
        # labelled against unlabelled data at the same recording: fine-tune on k images, bank of the same k images
        for k in sorted(df[df.method == "finetune"].k.unique()):
            if ((df.scoring == f"bank_{k}") & (df.method == "zero_shot")).any():
                add("P4_labels", proto, k, "fine-tune vs bank of the same size", person_scores(df, method="finetune", protocol=proto, k=k, draws=[0]),
                    person_scores(df, method="zero_shot", scoring=f"bank_{k}", protocol=proto))
    w = window_table(posthoc)
    for (proto, name), g in w[w.model == "new"].groupby(["protocol", "window"]):
        g = g.set_index("subject")
        add("P3_windows", proto, 0, f"all windows vs without {name} ms", g["full"], g["without"])
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    return out


def gain_predictors(df: pd.DataFrame) -> pd.DataFrame:
    """Post hoc and descriptive: does a person's accuracy with no calibration go with their gain from fine-tuning?"""
    rows = []
    for proto in ("rep", "avg"):
        zero = person_scores(df, method="zero_shot", protocol=proto)
        for k in sorted(df[df.method == "finetune"].k.unique()):
            gain = person_scores(df, method="finetune", protocol=proto, k=k) - zero
            r = spearmanr(zero, gain[zero.index])
            rows.append({"protocol": proto, "k": k, "n": len(zero), "spearman": r.statistic, "p": r.pvalue})
    return pd.DataFrame(rows)


def efficiency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Post hoc summary of each person's curve: the gain per doubling of calibration images (least-squares slope of
    top-1 against log2 k for k >= 200, all seeds and draws), and the curvature of a quadratic in log2 k (a negative
    value would mean the curve is bending towards a plateau)."""
    rows = []
    for proto in ("rep", "avg"):
        f = df[(df.target == "new") & (df.scoring == "cos") & (df.method == "finetune") & (df.protocol == proto)].groupby(["subject", "k"]).top1.mean().unstack() * 100
        ks = [k for k in f.columns if k >= 200]
        if len(ks) < 3:                     # too few sizes to fit a curve (smoke tests use tiny k)
            continue
        x = np.log2(ks)
        for s_, r in f[ks].iterrows():
            rows.append({"protocol": proto, "subject": s_, "slope_per_doubling": np.polyfit(x, r.values, 1)[0], "curvature": np.polyfit(x, r.values, 2)[0]})
    return pd.DataFrame(rows)


def efficiency_summary(eff: pd.DataFrame, per_person: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    if eff.empty:
        return pd.DataFrame()
    for proto, g in eff.groupby("protocol"):
        lo, hi = bootstrap_ci(g.slope_per_doubling.to_numpy())
        row = {"protocol": proto, "slope_mean": g.slope_per_doubling.mean(), "slope_ci_lo": lo, "slope_ci_hi": hi,
               "slope_positive": int((g.slope_per_doubling > 0).sum()), "n": len(g), "curvature_negative": int((g.curvature < 0).sum())}
        if per_person is not None and f"{proto}_scratch_long_all" in per_person:
            ratio = (per_person[f"{proto}_new_k5000"] / per_person[f"{proto}_scratch_long_all"]).to_numpy()
            a, b = bootstrap_ci(ratio)
            row.update(share_of_full_long=ratio.mean(), share_ci_lo=a, share_ci_hi=b)
        rows.append(row)
    return pd.DataFrame(rows)


def control_table(results: list[dict], subjects=None) -> pd.DataFrame:
    rows = []
    for r in results:
        s = r["meta"]["subject"]
        if "controls" not in r or (subjects is not None and s not in subjects):
            continue
        for k, e in r["controls"]["by_k"].items():
            for proto in ("rep", "avg"):
                rows.append({"subject": s, "k": int(k), "protocol": proto, **{c: e[c][proto]["cos"]["top1"] for c in ("true", "shuffled", "wrong_person")}})
    return pd.DataFrame(rows)


def budget(tests: pd.DataFrame, protocol="rep") -> int | None:
    """Smallest k with a gain that survives correction."""
    t = tests[(tests.family == "2_budget") & (tests.protocol == protocol) & (tests["diff"] > 0) & (tests.p_holm < 0.05)]
    return int(t.k.min()) if len(t) else None


def curve_table(df: pd.DataFrame, reps: int) -> pd.DataFrame:
    """Mean and 95% CI over people, for each method and k, in percent."""
    rows = []
    for (t, m, sc, proto, k), g in df.groupby(["target", "method", "scoring", "protocol", "k"]):
        for metric in ("top1", "top5", "mean_rank"):
            x = g.groupby("subject")[metric].mean().to_numpy() * (1 if metric == "mean_rank" else 100)
            lo, hi = bootstrap_ci(x) if len(x) > 1 else (np.nan, np.nan)
            rows.append({"target": t, "method": m, "scoring": sc, "protocol": proto, "k": k, "metric": metric,
                         "stimulus_min": k * reps * STIM_SECONDS / 60, "n": len(x), "mean": x.mean(), "ci_lo": lo, "ci_hi": hi, "sd": x.std(ddof=1) if len(x) > 1 else np.nan})
    return pd.DataFrame(rows)


def latex_budget(curve: pd.DataFrame, tests: pd.DataFrame) -> str:
    c = curve[(curve.target == "new") & (curve.metric == "top1")]

    def cell(method, proto, k, scoring="cos"):
        g = c[(c.method == method) & (c.protocol == proto) & (c.k == k) & (c.scoring == scoring)]
        return f"{g['mean'].iloc[0]:.1f} [{g.ci_lo.iloc[0]:.1f}, {g.ci_hi.iloc[0]:.1f}]" if len(g) else "--"

    def star(proto, k):
        t = tests[(tests.family == "2_budget") & (tests.protocol == proto) & (tests.k == k)]
        return "$^*$" if len(t) and t.p_holm.iloc[0] < 0.05 and t["diff"].iloc[0] > 0 else ""

    reps_min = {int(r.k): r.stimulus_min for r in c.itertuples()}
    lines = ["\\begin{tabular}{rrll}", "\\toprule", "$k$ & Stim. (min) & Realistic top-1 (\\%) & Averaged top-1 (\\%) \\\\", "\\midrule",
             f"0 & 0 & {cell('zero_shot', 'rep', 0)} & {cell('zero_shot', 'avg', 0)} \\\\"]
    for k in sorted(c[c.method == "finetune"].k.unique()):
        lines.append(f"{k} & {reps_min[int(k)]:.1f} & {cell('finetune', 'rep', k)}{star('rep', k)} & {cell('finetune', 'avg', k)}{star('avg', k)} \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def latex_scoring(curve: pd.DataFrame) -> str:
    """No calibration, by scoring rule. The transductive rules are kept apart, as the analysis plan requires."""
    c = curve[(curve.method == "zero_shot") & (curve.metric == "top1")]

    def cell(target, scoring, proto):
        g = c[(c.target == target) & (c.scoring == scoring) & (c.protocol == proto)]
        return f"{g['mean'].iloc[0]:.1f} [{g.ci_lo.iloc[0]:.1f}, {g.ci_hi.iloc[0]:.1f}]" if len(g) else "--"

    rows = [("Old target, cosine", "old", "cos"), ("New target, cosine", "new", "cos"), ("New target, bank CSLS (unlabelled EEG)", "new", "bank"),
            ("New target, CSLS (transductive)", "new", "csls"), ("New target, centred CSLS (transductive)", "new", "csls_centered"),
            ("New target, Procrustes-MNN (transductive)", "new", "procrustes_mnn")]
    lines = ["\\begin{tabular}{lll}", "\\toprule", "Target and scoring & Realistic top-1 (\\%) & Averaged top-1 (\\%) \\\\", "\\midrule"]
    lines += [f"{lab} & {cell(t, sc, 'rep')} & {cell(t, sc, 'avg')} \\\\" for lab, t, sc in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def reading_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if "reading" not in r:
            continue
        s = r["meta"]["subject"]
        blocks = {"new": r["reading"]["new"], "new_adapted": r["reading"]["new_adapted"], "old": r["baseline"]["reading"]}
        for model, b in blocks.items():
            for kind in ("rsa", "error_bias"):
                for space, v in b[kind].items():
                    rows.append({"subject": s, "model": model, "kind": kind, "space": space, "value": v})
    return pd.DataFrame(rows)


def occlusion_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if "occlusion" not in r:
            continue
        s = r["meta"]["subject"]
        blocks = {"new": r["occlusion"]["new"], "new_adapted": r["occlusion"]["new_adapted"], "old": r["baseline"]["occlusion"]}
        for model, b in blocks.items():
            rows.append({"subject": s, "model": model, "kind": "full", "name": "all", "top1": b["full"]})
            for kind in ("only_window", "without_group", "without_channel"):
                for name, v in b.get(kind, {}).items():
                    rows.append({"subject": s, "model": model, "kind": kind, "name": name, "top1": v})
    return pd.DataFrame(rows)


def oracle_table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"subject": r["meta"]["subject"], "seed": r["meta"]["seed"], **x} for r in results for x in r["oracle"]])


def timing_table(results: list[dict]) -> pd.DataFrame:
    rows = [{"subject": r["meta"]["subject"], "seed": r["meta"]["seed"], "stage": a, "seconds": b} for r in results for a, b in r["timings"].items()]
    return pd.DataFrame(rows)


def adapt_seconds(results: list[dict]) -> pd.DataFrame:
    rows = [{"k": x["k"], "seconds": x["seconds"], "best_step": x["best_step"]} for r in results for x in r["curve"] if x["method"] == "finetune"]
    return pd.DataFrame(rows).groupby("k").agg(seconds=("seconds", "mean"), best_step=("best_step", "mean"), at_last_step=("best_step", lambda s: float((s == s.max()).mean()))).reset_index()


def report(root: str | Path, out: str | Path, datasets=("things_eeg2", "alljoined"), quick: bool = False) -> dict:
    root, out = Path(root), Path(out)
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for ds in datasets:
        results = load_results(root, ds, quick)
        if not results:
            continue
        posthoc = load_posthoc(root, ds, quick)
        df = pd.concat([long_table(results), posthoc_long(posthoc)], ignore_index=True) if posthoc else long_table(results)
        reps = results[0]["meta"]["reps_per_query"]
        curve = curve_table(df, reps)
        tests = planned_tests(df, results)
        curve.to_csv(tdir / f"curve_{ds}.csv", index=False)
        tests.to_csv(tdir / f"tests_{ds}.csv", index=False)
        (tdir / f"budget_{ds}.tex").write_text(latex_budget(curve, tests))
        (tdir / f"scoring_{ds}.tex").write_text(latex_scoring(curve))
        df.to_csv(tdir / f"long_{ds}.csv", index=False)
        for name, t in (("reading", reading_table(results)), ("occlusion", occlusion_table(results)), ("oracle", oracle_table(results)),
                        ("controls", control_table(results)), ("timing", timing_table(results)), ("adapt", adapt_seconds(results))):
            t.to_csv(tdir / f"{name}_{ds}.csv", index=False)
        per_person = pd.DataFrame({f"{p}_{lab}": 100 * person_scores(df, t, m, protocol=p, k=k) for p in ("rep", "avg") for lab, t, m, k in
                                   (("old_k0", "old", "zero_shot", 0), ("new_k0", "new", "zero_shot", 0), ("new_k1000", "new", "finetune", 1000), ("new_k5000", "new", "finetune", 5000),
                                    ("scratch_all", "new", "scratch", int(df[df.method == "scratch"].k.max()) if (df.method == "scratch").any() else 0))})
        if posthoc:
            for p in ("rep", "avg"):
                per_person[f"{p}_scratch_long_all"] = 100 * person_scores(df, method="scratch_long", protocol=p, k=int(df[df.method == "scratch_long"].k.max()))
            posthoc_tests(df, posthoc).to_csv(tdir / f"tests_posthoc_{ds}.csv", index=False)
            window_table(posthoc).to_csv(tdir / f"windows_{ds}.csv", index=False)
            gain_predictors(df).to_csv(tdir / f"predictors_{ds}.csv", index=False)
        per_person.round(2).to_csv(tdir / f"per_person_{ds}.csv")
        sess = load_sessions(root, ds, quick)
        if sess:
            sessions_table(sess).to_csv(tdir / f"sessions_{ds}.csv", index=False)
            session_tests(sess).to_csv(tdir / f"tests_sessions_{ds}.csv", index=False)
            if any("neighbours" in r for r in sess):
                neighbour_table(sess).to_csv(tdir / f"neighbours_{ds}.csv", index=False)
                neighbour_tests(sess).to_csv(tdir / f"tests_neighbours_{ds}.csv", index=False)
        nr = load_neighbour_ranks(root, ds)
        if nr:
            neighbour_rank_table(nr).to_csv(tdir / f"neighbour_ranks_{ds}.csv", index=False)
            neighbour_rank_tests(nr).to_csv(tdir / f"tests_neighbour_ranks_{ds}.csv", index=False)
        eff = efficiency_table(df)
        eff.to_csv(tdir / f"efficiency_{ds}.csv", index=False)
        efficiency_summary(eff, per_person if posthoc else None).to_csv(tdir / f"efficiency_summary_{ds}.csv", index=False)
        onerep = load_onerep(root, ds, quick)
        if onerep:
            ot = onerep_table(onerep)
            ot.to_csv(tdir / f"onerep_{ds}.csv", index=False)
            onerep_tests(onerep).to_csv(tdir / f"tests_onerep_{ds}.csv", index=False)
            # the rerun repeats seed 0, draw 0 of the stored runs, so its 4-repetition scores check reproducibility
            stored = df[(df.seed == 0) & (df.draw == 0) & (df.scoring == "cos") & (df.protocol == "rep") & (df.target == "new") & df.method.isin(["zero_shot", "finetune"])]
            stored = stored.set_index(["subject", "k"]).top1
            again = ot[ot.test == "rep"].set_index(["subject", "k"]).top1
            common = again.index.intersection(stored.index)
            n_rerun = {"onerep_people": int(ot.subject.nunique()), "rerun_checked": int(len(common)),
                       "rerun_max_abs_diff_points": float(100 * (again[common] - stored[common]).abs().max()) if len(common) else None}
        else:
            n_rerun = {}
        n = {"n_people": int(df.subject.nunique()), "seeds": sorted(int(s) for s in df.seed.unique()), "n_results": len(results), "reps_per_query": reps,
             "budget_rep": budget(tests, "rep"), "budget_avg": budget(tests, "avg"), **n_rerun}
        if ds in LOOKED_AT and df.subject.nunique() > len(LOOKED_AT[ds]) + 1:
            keep = [s for s in df.subject.unique() if s not in LOOKED_AT[ds]]
            sens = planned_tests(df, results, keep)
            sens.to_csv(tdir / f"tests_{ds}_without_looked_at.csv", index=False)
            n["budget_rep_without_looked_at"] = budget(sens, "rep")
            # the smallest two-sided Wilcoxon p with this many people, times the number of budget tests:
            # above 0.05 means no budget test can survive correction, whatever the data say
            n_budget = int((sens.family == "2_budget").sum())
            n["holm_floor_without_looked_at"] = n_budget * 2 / 2 ** len(keep)
            un = [s for s in UNTOUCHED[ds] if s in set(df.subject)]
            if len(un) > 1:
                planned_tests(df, results, un).to_csv(tdir / f"tests_{ds}_untouched.csv", index=False)
        if df.seed.nunique() > 1:
            by_seed = df[(df.target == "new") & (df.scoring == "cos") & (df.method.isin(["zero_shot", "finetune"]))].groupby(["protocol", "method", "k", "seed"]).top1.mean().mul(100).unstack("seed")
            by_seed.round(2).to_csv(tdir / f"by_seed_{ds}.csv")
        numbers[ds] = n
    save_json(numbers, out / "numbers.json")
    return numbers
