"""Rank-based neighbouring-image control for Alljoined-1.6M, added after the third review (post hoc; see ANALYSIS_PLAN.md).

The first control (src/bench_sessions.py) counted how often a single test trial's top-1 guess was the image shown just
before or after it. A top-1 rate says little about whether the decoder's scores lean towards neighbours. Here, for every
single test trial and every lag in LAGS (positions within the same presentation sequence), we record:

  eligibility  whether the neighbour exists in the same sequence (else "boundary"), is one of the 200 gallery images
               (else "not_in_gallery"), and differs from the shown image (else "same_image");
  percentile   for an eligible neighbour x, the share of the other non-target gallery images it outscores
               (gallery minus the shown image and x; 0.5 means no preference, 1 means ranked first among non-targets);
  z            its similarity in standard deviations of the other non-target similarities for that trial;
  top1         whether it was the decoder's first guess.
  target_cos   the mean cosine, in the target space, between the neighbour and the shown image (against the mean over
               all gallery pairs), to check that neighbours are not by design unusually like or unlike the shown image.

Each trial also gets one matched random non-target: a gallery image drawn uniformly from those that are neither the
shown image nor any eligible neighbour of that trial (seeded by person). The same three numbers are computed for it on
the same eligible trials, so a neighbour preference shows up as a paired difference.

Uses the cached no-calibration encoder of seed 0 (the same model as the first control). No training.
Paper: Section 4.7 and the supplement. Usage: python -m src.bench_neighbours [--subjects 1 2]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src.bench import BenchFold
from src.bench_sessions import alljoined_rows
from src.eval.retrieval import similarity
from src.models.eeg_encoder import encode_array
from src.utils import ROOT, load_config, log, save_json

LAGS = (-2, -1, 1, 2)


def neighbour_ranks(S: np.ndarray, own: np.ndarray, nb: dict, seed: int) -> dict:
    """S: trials x gallery similarities; own: shown image's gallery index; nb: lag -> (codes, gallery index or -1).

    codes per trial: 0 eligible, 1 boundary, 2 not_in_gallery, 3 same_image."""
    n, g = S.shape
    rows = np.arange(n)
    s_own = S[rows, own]

    def stats(x):
        sx = S[rows, x]
        above = (S < sx[:, None]).sum(1) - (s_own < sx)          # non-targets other than x that x beats
        pct = above / (g - 2)
        others = np.ones_like(S, dtype=bool)
        others[rows, own] = False
        others[rows, x] = False
        mu = (S * others).sum(1) / (g - 2)
        sd = np.sqrt(((S - mu[:, None]) ** 2 * others).sum(1) / (g - 3))
        return pct, (sx - mu) / sd, (S.argmax(1) == x)

    rng = np.random.default_rng(seed)
    rand = np.empty(n, dtype=int)
    for i in range(n):
        bad = {int(own[i])} | {int(v[1][i]) for v in nb.values() if v[0][i] == 0}
        while True:
            c = int(rng.integers(g))
            if c not in bad:
                rand[i] = c
                break
    r_pct, r_z, r_top = stats(rand)
    out = {"n_trials": int(n), "own": {"top1": float((S.argmax(1) == own).mean()),
                                       "pct": float(np.mean(((S < s_own[:, None]).sum(1)) / (g - 1)))}}
    names = ["eligible", "boundary", "not_in_gallery", "same_image"]
    for lag, (codes, idx) in nb.items():
        ok = codes == 0
        row = {"counts": {nm: int((codes == c).sum()) for c, nm in enumerate(names)}, "n": int(ok.sum())}
        if ok.any():
            x = np.where(ok, idx, rand)
            n_pct, n_z, n_top = stats(x)
            row.update({"nb_pct": float(n_pct[ok].mean()), "rand_pct": float(r_pct[ok].mean()),
                        "nb_z": float(n_z[ok].mean()), "rand_z": float(r_z[ok].mean()),
                        "nb_top1": float(n_top[ok].mean()), "rand_top1": float(r_top[ok].mean())})
        out[str(lag)] = row
    return out


def neighbour_codes(sub: int, test_img: np.ndarray, gal_img: np.ndarray) -> dict:
    """For each lag, an eligibility code and the neighbour's gallery index for every non-dropped test trial."""
    md, te = alljoined_rows(sub, "stim_test")
    te_pos = md.index.get_indexer(te.index)               # row positions; one released index (sub-06) is not 0..n-1
    md = md.reset_index(drop=True)
    order = md.sort_values(["session", "block_id", "sequence_id", "sequence_image_id"], kind="mergesort").index.to_numpy()
    rank = np.empty(len(md), dtype=int)
    rank[order] = np.arange(len(md))
    img_of = md["image_path"].str[-9:-4].astype(int).to_numpy()
    seq_of = (md["session"].astype(str) + "-" + md["block_id"].astype(str) + "-" + md["sequence_id"].astype(str)).to_numpy()
    assert (img_of[te_pos] == test_img).all()
    pos = {int(gi): i for i, gi in enumerate(gal_img)}
    out = {}
    for lag in LAGS:
        codes = np.zeros(len(te), dtype=int)
        idx = np.full(len(te), -1)
        for j, r in enumerate(te_pos):
            rr = rank[r] + lag
            if rr < 0 or rr >= len(md) or seq_of[order[rr]] != seq_of[r]:
                codes[j] = 1
                continue
            im = int(img_of[order[rr]])
            if im not in pos:
                codes[j] = 2
            elif im == int(img_of[r]):
                codes[j] = 3
            else:
                idx[j] = pos[im]
        out[lag] = (codes, idx)
    return out


def run_person(sub: int, out_root=None, device=None, force: bool = False):
    out_root = out_root or ROOT / "results" / "bench"
    p = out_root / "posthoc_neighbours" / f"alljoined_sub-{sub:02d}.json"
    if p.exists() and not force:
        log(f"exists: {p.name}")
        return p
    t0 = time.time()
    f = BenchFold("alljoined", sub, 0, out_root, device=device)
    f.setup()
    T = f.target(f.bc["target"])
    enc, _ = f.encoder("new", T)
    x = f.norm(np.asarray(f.held.test_trials_eeg, dtype=np.float32))
    S = similarity(encode_array(enc, x, f.dev), T[f.gal_img]).cpu().numpy().astype(np.float64)
    pos = {int(gi): i for i, gi in enumerate(f.gal_img)}
    own = np.array([pos[int(i)] for i in f.held.test_trials_img])
    nb = neighbour_codes(sub, np.asarray(f.held.test_trials_img), np.asarray(f.gal_img))
    res = {"subject": sub, "dataset": "alljoined", **neighbour_ranks(S, own, nb, seed=sub)}
    G = T[f.gal_img].cpu().numpy().astype(np.float64)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    C = G @ G.T                                           # target-space cosine between gallery images
    res["target_cos_all_pairs"] = float(C[~np.eye(len(C), dtype=bool)].mean())
    for lag, (codes, idx) in nb.items():                  # are neighbours unusually (dis)similar to the shown image?
        ok = codes == 0
        res[str(lag)]["target_cos"] = float(C[own[ok], idx[ok]].mean())
    res["seconds"] = round(time.time() - t0, 1)
    save_json(res, p)
    log(f"saved {p.name}: own top1 {100 * res['own']['top1']:.2f} | " + " ".join(
        f"lag {l}: n {res[str(l)]['n']} pct {res[str(l)].get('nb_pct', float('nan')):.3f} vs {res[str(l)].get('rand_pct', float('nan')):.3f}"
        for l in LAGS))
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    a = ap.parse_args()
    from src.data.download import keep_awake
    keep_awake()
    for s in a.subjects or load_config("configs/alljoined.yaml")["dataset"]["subjects"]:
        run_person(s)


if __name__ == "__main__":
    main()
