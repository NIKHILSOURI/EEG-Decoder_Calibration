"""Additions to the benchmark decided after seeing the first fold, so reported as post hoc (see ANALYSIS_PLAN.md).

  without_window  accuracy with one time window blanked. The planned keep-one-window analysis sits at chance
                  on the first fold (an encoder trained on the full epoch cannot use one window alone), so it
                  says nothing about timing.
  scratch_long    the from-scratch comparison with 5x the gradient steps. The planned 1240 steps are far fewer
                  than the ~11,600 the cross-person encoder gets, which could understate the within-person ceiling.

Uses the saved seed-0 encoders. Usage: python -m src.bench_posthoc --dataset things_eeg2 [--subjects 1 2]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src.bench import BenchFold
from src.eval.retrieval import evaluate_sim, similarity
from src.models.eeg_encoder import encode_array
from src.utils import ROOT, load_config, log, save_json

LONG_STEPS = 6200
LONG_K = {"things_eeg2": [5000, "all"], "alljoined": [5000, "all"]}


def blank_window(x: np.ndarray, times: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.asarray(times) * 1000.0
    out = np.array(x, copy=True)
    out[..., (t >= a - 1e-6) & (t < b - 1e-6)] = 0
    return out


def without_window(f: BenchFold, model, T) -> dict:
    gal = T[f.gal_img]
    out = {}
    for p, (x, true) in f.Q.items():
        def top1(tx):
            return evaluate_sim(similarity(encode_array(model, tx, f.dev), gal), true, detail=False)["top1"]
        out[p] = {"full": top1(x), "without": {f"{a}-{b}": top1(blank_window(x, f.held.times, a, b)) for a, b in f.cfg["eval"]["time_windows_ms"]}}
    return out


def run_person(dataset: str, sub: int, out_root=None, quick: bool = False, device=None, config_overrides=None, force: bool = False, long_k=None):
    out_root = out_root or ROOT / "results" / "bench"
    p = out_root / "posthoc" / f"{dataset}_sub-{sub:02d}{'_quick' if quick else ''}.json"
    if p.exists() and not force:
        log(f"exists: {p.name}")
        return p
    t0 = time.time()
    f = BenchFold(dataset, sub, 0, out_root, device=device, quick=quick, config_overrides=config_overrides)
    f.setup()
    T, Tb = f.target(f.bc["target"]), f.target(f.bc["baseline_target"])
    enc, _ = f.encoder("new", T)
    benc, _ = f.encoder("old", Tb)
    i = f.context(f.bc["occlusion_k"], 0)
    adapted, _ = f.adapt(enc, f.px[i], T[f.pimg[i]], 0)
    res = {"subject": sub, "dataset": dataset, "long_steps": LONG_STEPS,
           "without_window": {"new": without_window(f, enc, T), "new_adapted": without_window(f, adapted, T), "old": without_window(f, benc, Tb)}}
    del adapted
    f.bc["scratch_steps"] = 8 if quick else LONG_STEPS
    res["scratch_long"] = f.scratch(T, "new", long_k or LONG_K[dataset])
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, p)
    log(f"saved {p.name} in {res['seconds'] / 60:.1f} min: " + " ".join(
        f"k={x['k']} avg {100 * x['scores']['avg']['cos']['top1']:.1f} rep {100 * x['scores']['rep']['cos']['top1']:.2f}" for x in res["scratch_long"]))
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["things_eeg2", "alljoined"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    a = ap.parse_args()
    from src.data.download import keep_awake
    keep_awake()
    for s in a.subjects or load_config(f"configs/{a.dataset}.yaml")["dataset"]["subjects"]:
        run_person(a.dataset, s)


if __name__ == "__main__":
    main()
