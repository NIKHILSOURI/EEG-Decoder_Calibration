"""Command-line entry point.

  python -m src.run within    --dataset things_eeg2 --subject 1          # build-order step 3 sanity check
  python -m src.run fold      --dataset things_eeg2 --subject 1 --seed 0 [--experiments main controls] [--quick]
  python -m src.run all       --dataset things_eeg2 [--seeds 0 1 2]      # every held-out subject x seed, resumable
  python -m src.run aggregate --dataset things_eeg2                       # stats CSV, LaTeX table, figures
  python -m src.run bench     --dataset things_eeg2 [--seeds 0 1 2] [--subjects 1 2]  # calibration benchmark, resumable
  python -m src.run bench_report                                          # its statistics, tables and figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from src.pipeline import ALL_EXPERIMENTS, run_and_save
from src.utils import ROOT, load_config, log, save_json


def cmd_within(a) -> None:
    from src.data.unified import fit_channel_norm, load_subject
    from src.eval.retrieval import topk_accuracy
    from src.features.clip_extract import load_clip
    from src.train.train_encoder import embed_test, train_encoder
    from src.utils import device, seed_everything

    cfg = load_config(f"configs/{a.dataset}.yaml", "configs/model.yaml")
    seed_everything(a.seed)
    sd = load_subject(cfg["dataset"]["cache_dir"], a.subject, cfg["dataset"]["channels"])
    clip = torch.from_numpy(load_clip(a.dataset))
    norm = fit_channel_norm([sd])
    dev = device()
    enc, info = train_encoder([sd], clip, norm, cfg["encoder"], a.seed, dev, epochs=a.epochs)
    e, img, _ = embed_test(enc, sd, norm, dev)
    acc = topk_accuracy(e, clip[img], np.arange(len(img)))
    log(f"within-subject sub-{a.subject:02d}: top1={acc['top1']:.3f} top5={acc['top5']:.3f} (chance 0.005/0.025)")
    save_json({"subject": a.subject, "acc": acc, "info": info},
              ROOT / "results" / a.dataset / f"within_sub-{a.subject:02d}_seed{a.seed}.json")


def cmd_fold(a) -> None:
    run_and_save(a.dataset, a.subject, a.seed, experiments=a.experiments, quick=a.quick, force=a.force)


def cmd_all(a) -> None:
    cfg = load_config(f"configs/{a.dataset}.yaml", "configs/model.yaml")
    seeds = a.seeds if a.seeds is not None else cfg["eval"]["seeds"]
    subs = a.subjects or cfg["dataset"]["heldout_subjects"]
    ablations = {"synth_ablation", "insample", "pure"}
    for seed in seeds:
        # ablation variants are trained for the ablation seeds only (budget); the main method,
        # baselines, controls, forgetting and brain maps run for every seed
        exps = a.experiments if seed in a.ablation_seeds else [e for e in a.experiments if e not in ablations]
        for s in subs:
            run_and_save(a.dataset, s, seed, experiments=exps, quick=a.quick)


def cmd_aggregate(a) -> None:
    from src.stats.tests import compare, load_results, main_table, summarise, to_latex
    from src.viz import figures as F

    rdir = ROOT / "results" / a.dataset
    results = load_results(rdir, a.dataset, include_quick=a.quick)
    if not results:
        raise SystemExit(f"no results in {rdir}")
    out = ROOT / "results" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    fig = ROOT / "results" / "figures"
    name = {"things_eeg2": "THINGS-EEG2", "alljoined": "Alljoined-1.6M"}[a.dataset]
    protocols = [results[0]["meta"].get("primary_protocol", "avg")] + list(results[0].get("secondary", {}))
    for proto in protocols:
        dfp = main_table(results, proto)
        for metric in ("top1", "top5"):
            summ, comp = summarise(dfp, metric), compare(dfp, metric=metric)
            tag = f"{a.dataset}_{proto}_{metric}"
            summ.to_csv(out / f"summary_{tag}.csv", index=False)
            comp.to_csv(out / f"stats_{tag}.csv", index=False)
            (out / f"table_{tag}.tex").write_text(to_latex(summ, comp))
            F.main_curve(dfp, fig / f"main_curve_{tag}", f"{name} ({proto} protocol)", metric=metric)
            print(f"\n=== {name} | protocol={proto} | {metric} (%) ===")
            print(summ.pivot(index="method", columns="k", values="mean").mul(100).round(2).to_string())
    df = main_table(results)
    summ, comp = summarise(df), compare(df)
    if any("controls" in r for r in results):
        F.controls_chart(results, fig / f"controls_{a.dataset}", name)
    if any("brainmaps" in r for r in results):
        F.time_curve(results, fig / f"time_{a.dataset}", name)
        F.topomaps(results, fig / f"topomap_{a.dataset}", name)
    if any("forgetting" in r for r in results):
        F.forgetting_plot(results, fig / f"forgetting_{a.dataset}", name)
    if df.method.str.startswith("icl_synth").any():
        F.synth_ablation(df, fig / f"synth_ablation_{a.dataset}", name)
    k50 = min(sorted(df.k.unique()), key=lambda k: abs(k - 50))
    images_json = ROOT / load_config(f"configs/{a.dataset}.yaml")["dataset"]["cache_dir"] / "images.json"
    try:
        F.retrieval_grid(results[0], images_json, fig / f"retrieval_grid_{a.dataset}", k=k50)
    except FileNotFoundError as e:
        log(f"retrieval grid skipped: {e}")
    print("\n=== ICL vs baselines, primary protocol, top-1 (Wilcoxon, Holm) ===")
    print(comp.round(4).to_string())
    log(f"wrote {out} and {fig}")


def cmd_bench(a) -> None:
    from src import bench

    subjects = a.subjects or load_config(f"configs/{a.dataset}.yaml")["dataset"]["subjects"]
    for seed in a.seeds:
        for s in subjects:
            bench.run_and_save(a.dataset, s, seed, quick=a.quick, force=a.force)


def cmd_bench_report(a) -> None:
    from src.stats.bench import report
    from src.viz.bench_figures import all_figures

    root, out = ROOT / "results" / "bench", ROOT / "results" / "paper"
    print(report(root, out))
    all_figures(root, out)
    log(f"wrote {out}")


def main() -> None:
    if sys.argv[1:] == ["bench_report"]:
        return cmd_bench_report(None)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("within", "fold", "all", "aggregate", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=["things_eeg2", "alljoined"])
        p.add_argument("--quick", action="store_true")
        if name in ("within", "fold"):
            p.add_argument("--subject", type=int, required=True)
            p.add_argument("--seed", type=int, default=0)
        if name == "within":
            p.add_argument("--epochs", type=int, default=None)
        if name in ("fold", "all"):
            p.add_argument("--experiments", nargs="*", default=list(ALL_EXPERIMENTS), choices=ALL_EXPERIMENTS)
        if name == "fold":
            p.add_argument("--force", action="store_true")
        if name == "bench":
            p.add_argument("--seeds", type=int, nargs="*", default=[0])
            p.add_argument("--subjects", type=int, nargs="*", default=None)
            p.add_argument("--force", action="store_true")
        if name == "all":
            p.add_argument("--seeds", type=int, nargs="*", default=None)
            p.add_argument("--subjects", type=int, nargs="*", default=None)
            p.add_argument("--ablation_seeds", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    from src.data.download import keep_awake
    keep_awake()                                     # long runs: no idle sleep while this process lives
    {"within": cmd_within, "fold": cmd_fold, "all": cmd_all, "aggregate": cmd_aggregate, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
