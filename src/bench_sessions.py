"""Cross-session calibration and a neighbouring-image control, added after review (post hoc; see ANALYSIS_PLAN.md).

  cross_session  Queries come only from test trials of the late sessions (3-4). Fine-tuning uses the same
                 k images twice: averaged over their repetitions from the early sessions (1-2), days earlier,
                 or over their repetitions from the late sessions, the same sessions as the test. Both use two
                 repetitions per image, so the difference is the cost of calibrating on another day.
  neighbours     Alljoined-1.6M only, where presentation order is released: single test trials scored against
                 the image shown just before and just after them in the same sequence. Above chance would
                 mean the decoder reads responses to neighbouring images.

Sessions. Alljoined-1.6M: the per-person metadata gives the session of every trial, and its non-dropped rows
match the released arrays in order. THINGS-EEG2: the release has no session field; the authors' preprocessing
concatenates sessions and shuffles repetitions with a fixed seed (20200220), which places training repetitions
1 and 3 in an image's earlier session (1 or 2) and 0 and 2 in its later one (3 or 4), and the test repetitions
listed in THINGS_LATE_TEST in sessions 3-4. Both datasets were whitened per session by their authors.

Paper: Section 4.7. Usage: python -m src.bench_sessions --dataset things_eeg2 [--subjects 1 2]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.bench import BenchFold
from src.data.unified import rep_queries
from src.eval.retrieval import evaluate_sim, similarity
from src.models.eeg_encoder import encode_array
from src.utils import ROOT, load_config, log, save_json

THINGS_EARLY_TRAIN, THINGS_LATE_TRAIN = (1, 3), (0, 2)
THINGS_LATE_TEST = sorted([3, 4, 8, 12, 15, 22, 24, 27, 28, 33, 45, 46, 47, 49, 55, 57, 63, 65, 71, 79,
                           0, 1, 6, 7, 11, 19, 26, 32, 36, 39, 41, 44, 48, 51, 52, 67, 69, 70, 72, 75])
SESSION_K = {"things_eeg2": [1000, 2000], "alljoined": [1000, 2000, 5000]}


def alljoined_rows(sub: int, partition: str) -> pd.DataFrame:
    md = pd.read_parquet(ROOT / "data" / "raw" / "alljoined" / "preprocessed_eeg" / f"sub-{sub:02d}" / "experiment_metadata_categories.parquet")
    return md, md[(md["partition"] == partition) & (~md["dropped"].astype(bool))]


def sessions(dataset: str, sub: int, held) -> tuple[np.ndarray, np.ndarray]:
    """True where a training trial, and a test trial, comes from the late sessions (3-4)."""
    if dataset == "things_eeg2":
        n_tr = held.train_eeg.shape[0] // 16540
        n_te = len(held.test_trials_img) // 200
        assert n_tr == 4 and n_te == 80, (n_tr, n_te)
        late_tr = np.isin(np.arange(len(held.train_img)) % 4, THINGS_LATE_TRAIN)
        late_te = np.isin(np.arange(len(held.test_trials_img)) % 80, THINGS_LATE_TEST)
        return late_tr, late_te
    _, tr = alljoined_rows(sub, "stim_train")
    _, te = alljoined_rows(sub, "stim_test")
    assert len(tr) == len(held.train_img) and len(te) == len(held.test_trials_img)
    return tr["session"].to_numpy() >= 3, te["session"].to_numpy() >= 3


def average_subset(x: np.ndarray, img: np.ndarray, mask: np.ndarray, wanted: np.ndarray):
    """Average the trials in mask for each wanted image; images with no such trial are dropped."""
    out, keep = [], []
    for w in wanted:
        rows = np.flatnonzero((img == w) & mask)
        if len(rows):
            out.append(np.asarray(x[rows], dtype=np.float32).mean(0))
            keep.append(w)
    return np.stack(out), np.asarray(keep)


def cross_session(f: BenchFold, enc, T, late_tr, late_te, ks) -> dict:
    held = f.held
    xq, iq = rep_queries(held.test_trials_eeg[late_te], held.test_trials_img[late_te], 4, 0)
    pos = {int(g): i for i, g in enumerate(f.gal_img)}
    true = np.array([pos[int(i)] for i in iq])
    xq = f.norm(xq)
    gal = T[f.gal_img]

    def score(m):
        return evaluate_sim(similarity(encode_array(m, xq, f.dev), gal), true, detail=False)

    out = {"n_queries": int(len(iq)), "none": score(enc), "by_k": {}}
    for k in ks:
        wanted = f.pimg[f.context(k, 0)]
        xe, ie = average_subset(held.train_eeg, held.train_img, ~late_tr, wanted)
        xl, il = average_subset(held.train_eeg, held.train_img, late_tr, wanted)
        both = np.intersect1d(ie, il)                    # same images in both conditions
        xe, xl = xe[np.isin(ie, both)], xl[np.isin(il, both)]
        row = {"n_images": int(len(both))}
        for name, x in (("early", xe), ("late", xl)):
            m, _ = f.adapt(enc, f.norm(x), T[both], 0)
            row[name] = score(m)
            del m
        out["by_k"][str(k)] = row
    return out


def neighbours(f: BenchFold, enc, T, sub: int) -> dict:
    """Single test trials against the previous and next image in their presentation sequence (Alljoined-1.6M)."""
    md, te = alljoined_rows(sub, "stim_test")
    md = md.reset_index(drop=True)
    order = md.sort_values(["session", "block_id", "sequence_id", "sequence_image_id"]).index.to_numpy()
    rank = np.empty(len(md), dtype=int)
    rank[order] = np.arange(len(md))
    img_of = md["image_path"].str[-9:-4].astype(int).to_numpy()
    seq_of = (md["session"].astype(str) + "-" + md["block_id"].astype(str) + "-" + md["sequence_id"].astype(str)).to_numpy()
    by_rank = order
    pos = {int(g): i for i, g in enumerate(f.gal_img)}
    x = f.norm(np.asarray(f.held.test_trials_eeg, dtype=np.float32))
    S = similarity(encode_array(enc, x, f.dev), T[f.gal_img])
    guess = S.argmax(1).numpy()
    res = {}
    for name, step in (("previous", -1), ("next", 1)):
        hits, n = 0, 0
        for j, r in enumerate(te.index.to_numpy()):
            rr = rank[r] + step
            if rr < 0 or rr >= len(md):
                continue
            nb = by_rank[rr]
            if seq_of[nb] != seq_of[r] or int(img_of[nb]) not in pos or img_of[nb] == img_of[r]:
                continue
            n += 1
            hits += int(guess[j] == pos[int(img_of[nb])])
        res[name] = {"top1": hits / max(n, 1), "n": n}
    own = np.array([pos[int(i)] for i in f.held.test_trials_img])
    res["own"] = {"top1": float((guess == own).mean()), "n": int(len(own))}
    return res


def run_person(dataset: str, sub: int, out_root=None, quick: bool = False, device=None, config_overrides=None, force: bool = False, ks=None):
    out_root = out_root or ROOT / "results" / "bench"
    p = out_root / "posthoc_sessions" / f"{dataset}_sub-{sub:02d}{'_quick' if quick else ''}.json"
    if p.exists() and not force:
        log(f"exists: {p.name}")
        return p
    t0 = time.time()
    f = BenchFold(dataset, sub, 0, out_root, device=device, quick=quick, config_overrides=config_overrides)
    f.setup()
    T = f.target(f.bc["target"])
    enc, _ = f.encoder("new", T)
    late_tr, late_te = sessions(dataset, sub, f.held)
    res = {"subject": sub, "dataset": dataset, "cross_session": cross_session(f, enc, T, late_tr, late_te, ks or SESSION_K[dataset])}
    if dataset == "alljoined":
        res["neighbours"] = neighbours(f, enc, T, sub)
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, p)
    cs = res["cross_session"]
    log(f"saved {p.name} in {res['seconds'] / 60:.1f} min: none {100 * cs['none']['top1']:.2f} " + " ".join(
        f"k={k} early {100 * v['early']['top1']:.2f} late {100 * v['late']['top1']:.2f}" for k, v in cs["by_k"].items())
        + (f" | own {100 * res['neighbours']['own']['top1']:.2f} prev {100 * res['neighbours']['previous']['top1']:.2f} next {100 * res['neighbours']['next']['top1']:.2f}" if "neighbours" in res else ""))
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
