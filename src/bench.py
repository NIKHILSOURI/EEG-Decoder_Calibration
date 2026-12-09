"""Calibration-budget benchmark, one leave-one-subject-out fold: how accuracy for a new person grows with
the number of labelled images recorded from them. Writes one JSON per (dataset, subject, seed).

Each seed trains a new encoder on the other people, then scores:
  zero_shot   no labels: plain cosine, CSLS (needs all test queries), bank (needs the person's unlabelled
              training EEG, but no test queries), centred CSLS and Procrustes-MNN
  curve       fine-tune the whole encoder on k labelled images; identity-prior ridge and kNN on the embedding
  oracle      ridge with hindsight alpha, an upper bound for anything that only corrects the final embedding
Runs for the extras seeds only:
  baseline    the same encoder trained on the old target (final CLIP output)
  scratch     a new encoder trained on the person's own k images only; k=all is the within-person ceiling
  controls    shuffled labels, another person's context, noise queries
  reading     structure of the predictions against each image-model layer and raw pixels
  occlusion   accuracy with only one time window, or without one electrode group or channel

Leakage rules: the held-out person contributes nothing to the encoder or the normalisation, the context comes
only from their training images, and test images are only ever queries and gallery. Contexts are nested:
for one draw, the k=50 images are also part of k=100.

Paper: Sections 3.2-3.4 (protocol, targets, calibration and comparisons).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from src.baselines.csls import bank_csls, csls, csls_centered, procrustes_mnn
from src.baselines.finetune import adapt_encoder
from src.baselines.knn import knn_predict
from src.baselines.ridge import ridge_predict
from src.data.unified import fit_channel_norm, load_subject, rep_queries
from src.eval.brainmaps import channel_groups, occlude, time_mask
from src.eval.controls import noise_like
from src.eval.reading import error_bias, pixel_vectors, rsa, similarity_matrix
from src.eval.retrieval import evaluate_sim, similarity
from src.features.clip_extract import load_clip
from src.features.targets import load_layer, load_target
from src.models.eeg_encoder import EEGEncoder, encode_array
from src.train.train_encoder import average_images, train_encoder
from src.utils import ROOT, config_hash, device as default_device, load_config, load_json, log, save_json, seed_everything


def quick_overrides(cfg: dict) -> None:
    """Tiny settings for smoke tests."""
    cfg["encoder"].update(epochs=2, batch_size=64)
    cfg["baselines"].update(finetune_steps=5)
    cfg["bench"].update(k_values=[5, 25, 100], embedding_max_k=25, oracle_k=[25, "all"], oracle_alphas=[1.0, 100.0],
                        baseline_k=[25], control_k=[25], scratch_k=[100, "all"], scratch_steps=4, bank_sizes=[50],
                        draws_small=2, small_k_limit=25, occlusion_k=25)


def scores(q: torch.Tensor, gal: torch.Tensor, true, bank: torch.Tensor, k: int, dev) -> dict:
    S = similarity(q, gal)
    return {"cos": evaluate_sim(S, true, detail=False), "csls": evaluate_sim(csls(S, k), true, detail=False),
            "bank": evaluate_sim(bank_csls(q, gal, bank, k, dev), true, detail=False)}


class BenchFold:
    def __init__(self, dataset: str, held_out: int, seed: int, out_root: Path, device=None, quick: bool = False,
                 config_overrides: dict | None = None):
        self.cfg = load_config(f"configs/{dataset}.yaml", "configs/model.yaml", "configs/bench.yaml")
        if quick:
            quick_overrides(self.cfg)
        for sec, kv in (config_overrides or {}).items():
            self.cfg[sec].update(kv)
        self.dataset, self.s, self.seed, self.quick = dataset, held_out, seed, quick
        self.dev = device or default_device()
        self.out_root = Path(out_root)
        (self.out_root / "models").mkdir(parents=True, exist_ok=True)
        self.bc, self.ec = self.cfg["bench"], self.cfg["encoder"]
        self.csls_k = self.cfg["baselines"]["csls_k"]
        self.timings: dict[str, float] = {}

    def _t(self, name: str, t0: float) -> None:
        self.timings[name] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        ds = self.cfg["dataset"]
        self.subs = {s: load_subject(ds["cache_dir"], s, ds["channels"]) for s in ds["subjects"]}
        self.train_ids = [s for s in ds["subjects"] if s != self.s]
        self.norm = fit_channel_norm([self.subs[s] for s in self.train_ids], seed=0)
        self.held = held = self.subs[self.s]
        px, self.pimg, _ = average_images(held)
        self.px = self.norm(px)
        r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
        qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, self.seed)
        self.gal_img = np.asarray(held.test_img)
        pos = {int(g): i for i, g in enumerate(self.gal_img)}
        self.Q = {"avg": (self.norm(np.asarray(held.test_eeg, dtype=np.float32)), np.arange(len(self.gal_img))),
                  "rep": (self.norm(qx), np.array([pos[int(i)] for i in qimg]))}
        self.reps = r

    def target(self, name: str) -> torch.Tensor:
        return load_target(name, self.dataset, self.bc["layer_dir"], self.cfg["clip"]["cache_dir"], self.dev)

    def encoder(self, tag: str, T: torch.Tensor) -> tuple[EEGEncoder, dict]:
        path = self.out_root / "models" / f"{self.dataset}_sub-{self.s:02d}_{tag}_seed{self.seed}{'_quick' if self.quick else ''}.pt"
        if path.exists():
            enc = EEGEncoder(self.held.n_channels, self.held.n_times, T.shape[1], **self.ec).to(self.dev)
            ck = torch.load(path, map_location=self.dev, weights_only=False)
            enc.load_state_dict(ck["state"])
            log(f"loaded {path.name}")
            return enc.eval(), ck["info"]
        t0 = time.time()
        seed_everything(self.seed)
        enc, info = train_encoder([self.subs[s] for s in self.train_ids], T, self.norm, self.ec, self.seed, self.dev,
                                  allowed_img=None, verbose=False)
        info["subjects"] = self.train_ids
        torch.save({"state": enc.state_dict(), "info": info}, path)
        self._t(f"encoder_{tag}", t0)
        log(f"[sub-{self.s:02d} seed {self.seed}] trained {tag} encoder in {time.time() - t0:.0f}s")
        return enc, info

    # ------------------------------------------------------------------ scoring
    def score_model(self, model, T: torch.Tensor) -> dict:
        gal = T[self.gal_img]
        bank = encode_array(model, self.px, self.dev)
        return {p: scores(encode_array(model, x, self.dev), gal, true, bank, self.csls_k, self.dev)
                for p, (x, true) in self.Q.items()}

    def context(self, k: int, draw: int) -> np.ndarray:
        """The same images for every method, target and control at a given (subject, seed, draw, k)."""
        return np.sort(np.random.default_rng(1000 * self.seed + draw).permutation(len(self.px))[:k])

    def draws(self, k: int) -> int:
        return self.bc["draws_small"] if k <= self.bc["small_k_limit"] else self.bc["draws_large"]

    def adapt(self, enc, ctx_x, ctx_v, draw: int):
        fc = self.cfg["baselines"]
        t0 = time.time()
        m, info = adapt_encoder(enc, ctx_x, ctx_v, fc["finetune_steps"], fc["finetune_lr"], self.dev, 1000 * self.seed + draw)
        return m, {"best_step": info["steps"], "seconds": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ parts
    def zero_shot(self, enc, T) -> dict:
        out = self.score_model(enc, T)
        gal = T[self.gal_img]
        bank = encode_array(enc, self.px, self.dev)
        for p, (x, true) in self.Q.items():
            q = encode_array(enc, x, self.dev)
            out[p]["csls_centered"] = evaluate_sim(csls_centered(q, gal, self.csls_k), true, detail=False)
            out[p]["procrustes_mnn"] = evaluate_sim(procrustes_mnn(q, gal, self.csls_k, self.cfg["baselines"]["procrustes_iters"]), true, detail=False)
            for n in self.bc["bank_sizes"]:
                sub = bank[torch.as_tensor(self.context(min(n, len(bank)), 0))]
                out[p][f"bank_{n}"] = evaluate_sim(bank_csls(q, gal, sub, self.csls_k, self.dev), true, detail=False)
        return out

    def finetune_curve(self, enc, T, ks, draws=None, tag="curve") -> list[dict]:
        rows = []
        for k in ks:
            for d in range(draws or self.draws(k)):
                i = self.context(k, d)
                m, info = self.adapt(enc, self.px[i], T[self.pimg[i]], d)
                rows.append({"method": "finetune", "k": k, "draw": d, **info, "scores": self.score_model(m, T)})
                del m
            torch.cuda.empty_cache()
            r = [x for x in rows if x["k"] == k]
            log(f"[sub-{self.s:02d} seed {self.seed}] {tag} k={k}: avg {100 * np.mean([x['scores']['avg']['cos']['top1'] for x in r]):.1f} "
                f"rep {100 * np.mean([x['scores']['rep']['cos']['top1'] for x in r]):.2f}")
        return rows

    def embedding_curve(self, enc, T) -> list[dict]:
        """Corrections that leave the encoder alone and act on its final embedding."""
        rows = []
        pe = encode_array(enc, self.px, self.dev)
        gal = T[self.gal_img]
        fc = self.cfg["baselines"]
        qe = {p: encode_array(enc, x, self.dev).to(self.dev) for p, (x, _) in self.Q.items()}
        for k in [k for k in self.bc["k_values"] if k <= self.bc["embedding_max_k"]]:
            for d in range(self.draws(k)):
                i = self.context(k, d)
                E, V = pe[torch.as_tensor(i)].to(self.dev), T[self.pimg[i]].to(self.dev)
                for name, fn in (("ridge", lambda q: ridge_predict(q, E, V, fc["ridge_alphas"])[0]),
                                 ("knn", lambda q: knn_predict(q, E, V, fc["knn_temps"])[0])):
                    sc = {p: {"cos": evaluate_sim(similarity(fn(qe[p]).cpu(), gal), self.Q[p][1], detail=False)} for p in qe}
                    rows.append({"method": name, "k": k, "draw": d, "scores": sc})
        return rows

    def oracle(self, enc, T) -> list[dict]:
        """Identity-prior ridge with the alpha that scores best on the test set, so an upper bound (not a method)."""
        pe = encode_array(enc, self.px, self.dev).double().to(self.dev)
        pv = T[self.pimg].double().to(self.dev)
        gal, D = T[self.gal_img], pe.shape[1]
        qe = {p: encode_array(enc, x, self.dev).double().to(self.dev) for p, (x, _) in self.Q.items()}
        rows = []
        for k in self.bc["oracle_k"]:
            kk = len(pe) if k == "all" else int(k)
            i = torch.as_tensor(self.context(kk, 0), device=self.dev)
            E, Y = pe[i], pv[i] - pe[i]
            EE, EY = E.T @ E, E.T @ Y
            best = {p: 0.0 for p in qe}
            for a in self.bc["oracle_alphas"]:
                W = torch.linalg.solve(EE + a * torch.eye(D, dtype=E.dtype, device=self.dev), EY)
                for p in qe:
                    pred = (qe[p] + qe[p] @ W).float().cpu()
                    best[p] = max(best[p], evaluate_sim(similarity(pred, gal), self.Q[p][1], detail=False)["top1"])
            rows.append({"k": kk, **best})
        return rows

    def scratch(self, T, tag: str, ks) -> list[dict]:
        """A new encoder trained on the held-out person's own images, with the same number of gradient steps at every k."""
        rows = []
        for k in ks:
            kk = len(self.px) if k == "all" else int(k)
            imgs = self.pimg[self.context(kk, 0)]
            n_tr = kk - max(1, int(0.03 * kk))
            spe = max(1, n_tr // min(self.ec["batch_size"], n_tr))
            t0 = time.time()
            seed_everything(self.seed)
            enc, _ = train_encoder([self.held], T, self.norm, self.ec, self.seed, self.dev, allowed_img=imgs,
                                   epochs=max(1, math.ceil(self.bc["scratch_steps"] / spe)), verbose=False)
            rows.append({"target": tag, "k": kk, "seconds": round(time.time() - t0, 1), "scores": self.score_model(enc, T)})
            del enc
            torch.cuda.empty_cache()
        return rows

    def controls(self, enc, T) -> dict:
        other = self.train_ids[0]
        od = self.subs[other]
        ox, oimg, _ = average_images(od)
        ox = self.norm(ox)
        opos = {int(g): j for j, g in enumerate(oimg)}
        oq = self.norm(np.asarray(od.test_eeg, dtype=np.float32))
        otrue = np.arange(len(oq))
        ogal = T[np.asarray(od.test_img)]

        def on_other(model):
            return evaluate_sim(similarity(encode_array(model, oq, self.dev), ogal), otrue, detail=False)["top1"]

        noise_q = encode_array(enc, noise_like(self.Q["avg"][0], self.seed), self.dev)
        out = {"other_subject": other, "note": "the other person was in the encoder's training set",
               "other_before": on_other(enc),
               "noise_query_top1": evaluate_sim(similarity(noise_q, T[self.gal_img]), self.Q["avg"][1], detail=False)["top1"],
               "by_k": {}}
        for k in self.bc["control_k"]:
            i = self.context(k, 0)
            ctx_v = T[self.pimg[i]]
            m, _ = self.adapt(enc, self.px[i], ctx_v, 0)
            entry = {"true": self.score_model(m, T), "other_after_true_adaptation": on_other(m)}
            del m
            m, _ = self.adapt(enc, self.px[i], ctx_v[torch.as_tensor(np.random.default_rng(self.seed + 1).permutation(k))], 0)
            entry["shuffled"] = self.score_model(m, T)
            del m
            sel = [j for j, im in enumerate(self.pimg[i]) if int(im) in opos]
            oi = [opos[int(self.pimg[i][j])] for j in sel]
            m, _ = self.adapt(enc, ox[oi], ctx_v[torch.as_tensor(sel)], 0)
            entry["wrong_person"] = self.score_model(m, T)
            entry["wrong_person_n"] = len(sel)
            del m
            out["by_k"][str(k)] = entry
            torch.cuda.empty_cache()
        return out

    def reference_spaces(self) -> dict[str, np.ndarray]:
        """Image-by-image similarity of the 200 test images in each reference space."""
        refs = {}
        idx = torch.as_tensor(self.gal_img)
        for L in self.bc["rsa_layers"]:
            refs[f"L{L}"] = similarity_matrix(load_layer(f"L{L}_mean", self.bc["layer_dir"])[idx])
        refs["final"] = similarity_matrix(torch.from_numpy(load_clip(self.dataset, self.cfg["clip"]["cache_dir"]))[idx])
        try:
            d = load_json(Path(ROOT) / self.cfg["dataset"]["cache_dir"] / "images.json")
            refs["pixels"] = similarity_matrix(pixel_vectors(d["root"], [d["images"][int(i)]["file"] for i in self.gal_img]))
        except OSError as e:
            log(f"pixel reference skipped: {e}")
        return refs

    def reading(self, model, T, refs) -> dict:
        x, _ = self.Q["avg"]
        q = encode_array(model, x, self.dev)
        return {"rsa": rsa(q, refs), "error_bias": error_bias(similarity(q, T[self.gal_img]), refs)}

    def occlusion(self, model, T, channels: bool) -> dict:
        x, true = self.Q["avg"]
        gal = T[self.gal_img]

        def top1(tx):
            return evaluate_sim(similarity(encode_array(model, tx, self.dev), gal), true, detail=False)["top1"]

        groups = channel_groups(list(self.held.ch_names))
        out = {"full": top1(x),
               "only_window": {f"{a}-{b}": top1(time_mask(x, self.held.times, a, b)) for a, b in self.cfg["eval"]["time_windows_ms"]},
               "without_group": {g: top1(occlude(x, idx)) for g, idx in groups.items()},
               "groups": {g: [self.held.ch_names[i] for i in idx] for g, idx in groups.items()}}
        if channels:
            out["without_channel"] = {self.held.ch_names[c]: top1(occlude(x, [c])) for c in range(self.held.n_channels)}
        return out

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        t_start = time.time()
        self.setup()
        res = {"meta": self._meta()}
        T = self.target(self.bc["target"])
        enc, info = self.encoder("new", T)
        res["encoder"] = {"n_pairs": info.get("n_pairs"), "n_val": info.get("n_val"), "last": info["history"][-1]}
        t0 = time.time()
        res["zero_shot"] = self.zero_shot(enc, T)
        self._t("zero_shot", t0)
        log(f"[sub-{self.s:02d} seed {self.seed}] zero-shot avg {100 * res['zero_shot']['avg']['cos']['top1']:.1f} "
            f"rep {100 * res['zero_shot']['rep']['cos']['top1']:.2f}")
        t0 = time.time()
        res["curve"] = self.finetune_curve(enc, T, self.bc["k_values"])
        self._t("curve_finetune", t0)
        t0 = time.time()
        res["curve"] += self.embedding_curve(enc, T)
        self._t("curve_embedding", t0)
        t0 = time.time()
        res["oracle"] = self.oracle(enc, T)
        self._t("oracle", t0)
        torch.cuda.empty_cache()
        if self.seed in self.bc["extras_seeds"]:
            self.extras(res, enc, T)
        self.timings["total"] = round(time.time() - t_start, 1)
        res["timings"] = self.timings
        return res

    def extras(self, res: dict, enc, T) -> None:
        t0 = time.time()
        refs = self.reference_spaces()
        i = self.context(self.bc["occlusion_k"], 0)
        adapted, _ = self.adapt(enc, self.px[i], T[self.pimg[i]], 0)
        res["reading"] = {"new": self.reading(enc, T, refs), "new_adapted": self.reading(adapted, T, refs)}
        res["occlusion"] = {"new": self.occlusion(enc, T, True), "new_adapted": self.occlusion(adapted, T, False)}
        del adapted
        self._t("reading_occlusion", t0)
        t0 = time.time()
        res["controls"] = self.controls(enc, T)
        self._t("controls", t0)
        t0 = time.time()
        res["scratch"] = self.scratch(T, "new", self.bc["scratch_k"])
        self._t("scratch_new", t0)
        Tb = self.target(self.bc["baseline_target"])
        benc, _ = self.encoder("old", Tb)
        t0 = time.time()
        res["baseline"] = {"target": self.bc["baseline_target"], "zero_shot": self.zero_shot(benc, Tb),
                           "curve": self.finetune_curve(benc, Tb, self.bc["baseline_k"], draws=1, tag="old target"),
                           "reading": self.reading(benc, Tb, refs), "occlusion": self.occlusion(benc, Tb, True)}
        self._t("baseline_eval", t0)
        t0 = time.time()
        res["baseline"]["scratch"] = self.scratch(Tb, "old", ["all"])
        self._t("scratch_old", t0)

    def _meta(self) -> dict:
        return {"dataset": self.dataset, "subject": self.s, "seed": self.seed, "quick": self.quick,
                "config_hash": config_hash(self.cfg), "config": self.cfg, "device": str(self.dev), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu",
                "train_subjects": self.train_ids, "reps_per_query": self.reps, "n_rep_queries": len(self.Q["rep"][0]),
                "n_pool_images": len(self.px), "ch_names": list(self.held.ch_names), "times": list(map(float, self.held.times))}


def result_path(out_root: Path, dataset: str, sub: int, seed: int, quick: bool = False) -> Path:
    return Path(out_root) / dataset / f"{dataset}_sub-{sub:02d}_seed{seed}{'_quick' if quick else ''}.json"


def run_and_save(dataset: str, sub: int, seed: int, out_root: str | Path | None = None, quick: bool = False, device=None,
                 force: bool = False, **kw) -> Path:
    out_root = Path(out_root) if out_root else ROOT / "results" / "bench"
    p = result_path(out_root, dataset, sub, seed, quick)
    if p.exists() and not force:
        log(f"exists: {p.name}")
        return p
    res = BenchFold(dataset, sub, seed, out_root, device=device, quick=quick, **kw).run()
    save_json(res, p)
    log(f"saved {p.name} ({res['timings']['total'] / 60:.1f} min) {res['timings']}")
    return p
