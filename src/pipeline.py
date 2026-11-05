"""One leave-one-subject-out fold, end to end: encoder, embedding banks, ICL variants,
all baselines over k, and the E2-E6 analyses. Writes one JSON per (dataset, subject, seed).

Leakage rules enforced here:
  * the held-out subject contributes nothing to training (encoder, normalisation, ICL);
  * its context comes only from its training-image trials, its queries only from test images;
  * test concepts never occur in any training split or context;
  * every method sees exactly the same context rows for a given (subject, k, seed).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.baselines.adapter_ft import adapt_spatial
from src.baselines.csls import csls, csls_centered, procrustes_mnn
from src.baselines.finetune import adapt_encoder
from src.baselines.knn import knn_predict
from src.baselines.ridge import ridge_predict
from src.data.episodes import Bank, EpisodeSampler, align, context_indices
from src.data.synthetic_subjects import apply_to_average as synth_apply_avg
from src.data.synthetic_subjects import make_synthetic_set
from src.data.unified import (concept_of, concept_split, fit_channel_norm, images_of_concepts, load_subject,
                              rep_queries)
from src.eval.attention import attention_semantics
from src.eval.brainmaps import channel_groups, occlude, time_mask
from src.eval.controls import noise_like, permutation_test, shuffled_context
from src.eval.forgetting import zero_shot_on
from src.eval.retrieval import evaluate_sim, similarity
from src.features.clip_extract import load_clip
from src.models.eeg_encoder import EEGEncoder, encode_array
from src.models.icl_transformer import ICLDecoder
from src.train.train_encoder import average_images, embed_images, embed_test, train_encoder
from src.train.train_icl import icl_predict, make_val_set, train_icl
from src.utils import ROOT, config_hash, device as default_device, git_commit, load_config, log, save_json, seed_everything

ALL_EXPERIMENTS = ("main", "synth_ablation", "insample", "pure", "forgetting", "controls", "brainmaps",
                   "attention")


def quick_overrides(cfg: dict) -> None:
    """Tiny settings for smoke tests."""
    cfg["encoder"].update(epochs=2, batch_size=64)
    cfg["icl"].update(steps=60, val_every=30, episodes_per_batch=8, d_model=32, n_layers=2, n_heads=2,
                      k_values=[0, 5, 10])
    cfg["icl"]["synth_per_subject"] = 1
    cfg["baselines"].update(finetune_steps=5, adapter_steps=5)
    cfg["eval"].update(k_values=[0, 5, 10], n_permutations=50, forgetting_old_subjects=2)


class Fold:
    def __init__(self, dataset: str, held_out: int, seed: int, out_root: Path, device=None,
                 quick: bool = False, config_overrides: dict | None = None, extra_configs=()):
        self.cfg = load_config(f"configs/{dataset}.yaml", "configs/model.yaml", *extra_configs)
        if quick:
            quick_overrides(self.cfg)
        for sec, kv in (config_overrides or {}).items():
            self.cfg[sec].update(kv)
        self.dataset, self.s, self.seed, self.quick = dataset, held_out, seed, quick
        self.dev = device or default_device()
        self.out_root = Path(out_root)
        self.model_dir = self.out_root / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ setup
    def _t(self, name: str, t0: float) -> None:
        self.timings[name] = round(time.time() - t0, 1)

    def setup(self) -> None:
        t0 = time.time()
        ds, ec = self.cfg["dataset"], self.cfg["encoder"]
        seed_everything(self.seed)
        # encoders (and the concept split they were trained on) can be shared across seeds;
        # the seed then varies ICL training, synthetic subjects and context sampling
        self.enc_seed = 0 if ec.get("share_across_seeds", True) else self.seed
        self.subs = {s: load_subject(ds["cache_dir"], s, ds["channels"]) for s in ds["subjects"]}
        if self.s not in self.subs:
            raise ValueError(f"held-out subject {self.s} not in {list(self.subs)}")
        self.train_ids = [s for s in ds["subjects"] if s != self.s]
        K = self.cfg["icl"]["crossfit_groups"]
        self.groups = [self.train_ids[j::K] for j in range(K)]
        self.clip = torch.from_numpy(load_clip(self.dataset, self.cfg["clip"]["cache_dir"]))
        self.norm = fit_channel_norm([self.subs[s] for s in self.train_ids], seed=0)
        A, B = concept_split(self.enc_seed, ec["concept_frac_A"])
        rng = np.random.default_rng(self.enc_seed + 1)
        n_val = max(30, int(0.15 * len(B)))
        Bp = rng.permutation(B)
        self.img_A = images_of_concepts(A)
        self.img_Btr = images_of_concepts(np.sort(Bp[n_val:]))
        self.img_Bval = images_of_concepts(np.sort(Bp[:n_val]))
        held = self.subs[self.s]
        self.times, self.ch_names = held.times, held.ch_names
        self._t("setup", t0)

    # ------------------------------------------------------------------ encoders
    def encoder(self, group: int | None = None) -> EEGEncoder:
        """group=None: encoder on all training subjects (used at test time by every method).
        group=j: cross-fitting encoder trained without the subjects of group j; it embeds
        group j's data for ICL meta-training, so episodes look like an unseen person."""
        ec = self.cfg["encoder"]
        subs = self.train_ids if group is None else [s for s in self.train_ids if s not in self.groups[group]]
        tag = "all" if group is None else f"g{group}of{len(self.groups)}"
        path = self.model_dir / f"enc_sub-{self.s:02d}_{tag}_seed{self.enc_seed}{'_quick' if self.quick else ''}.pt"
        C, T = self.subs[self.s].n_channels, self.subs[self.s].n_times
        if path.exists():
            enc = EEGEncoder(C, T, self.clip.shape[1], **ec).to(self.dev)
            ck = torch.load(path, map_location=self.dev, weights_only=False)
            enc.load_state_dict(ck["state"])
            self.enc_info[tag] = ck["info"]
            log(f"loaded encoder {path.name}")
            return enc.eval()
        t0 = time.time()
        log(f"training encoder {tag} on subjects {subs}")
        enc, info = train_encoder([self.subs[s] for s in subs], self.clip, self.norm, ec, self.enc_seed,
                                  self.dev, allowed_img=self.img_A)
        info["subjects"] = subs
        torch.save({"state": enc.state_dict(), "info": info}, path)
        self.enc_info[tag] = info
        self._t(f"encoder_{tag}", t0)
        return enc

    # ------------------------------------------------------------------ banks
    def build_banks(self, enc_all: EEGEncoder, enc_groups: list[EEGEncoder], insample: bool) -> None:
        """Embedding banks over concept split B, cross-fitted: each training subject is
        embedded by the encoder that never saw it. One training subject (the last) is kept
        out of meta-training entirely and used for checkpoint selection, so validation
        rewards inferring a new person from context rather than memorising known people.
        insample=True also builds banks from enc_all (the in-sample ablation)."""
        t0 = time.time()
        ic, sc = self.cfg["icl"], self.cfg["synthetic"]
        img_B = np.concatenate([self.img_Btr, self.img_Bval])
        self.val_id = self.train_ids[-1]
        self.real_tr, self.synth_tr, self.real_tr_insample = [], [], []
        C = self.subs[self.s].n_channels
        for s in self.train_ids:
            g = next(j for j, grp in enumerate(self.groups) if s in grp)
            enc = enc_groups[g]
            if s == self.val_id:
                e, img, _ = embed_images(enc, self.subs[s], self.norm, self.dev, img_subset=img_B)
                val_bank = Bank(f"sub-{s:02d}-val", e, img)
                continue
            x, img, n_reps = average_images(self.subs[s], self.img_Btr)
            self.real_tr.append(Bank(f"sub-{s:02d}", encode_array(enc, self.norm(x), self.dev), img))
            if insample:
                self.real_tr_insample.append(Bank(f"sub-{s:02d}-in", encode_array(enc_all, self.norm(x), self.dev), img))
            params = make_synthetic_set(C, ic["synth_per_subject"], seed=1000 * self.seed + s, cfg=sc)
            for i, p in enumerate(params):
                xs = synth_apply_avg(x, p, n_reps)
                self.synth_tr.append(Bank(f"synth-{s:02d}-{i}", encode_array(enc, self.norm(xs), self.dev), img,
                                          synthetic=True))
        n_way = min(200, len(np.unique(concept_of(val_bank.img))) - 10)
        k_val = min(50, max(ic["k_values"]))
        self.val_sets = [make_val_set(val_bank, self.clip, k=k_val, n_way=n_way, seed=self.seed + i) for i in range(3)]
        self._t("banks", t0)

    def sampler(self, synth_ratio: float, seed_offset: int = 0, insample: bool = False) -> EpisodeSampler:
        ic = self.cfg["icl"]
        real = self.real_tr_insample if insample else self.real_tr
        return EpisodeSampler(real, self.synth_tr, self.clip, ic["k_values"], ic["queries_per_episode"],
                              synth_ratio, seed=self.seed * 100 + seed_offset, device=self.dev)

    def icl_cfg(self, **over) -> dict:
        return {**self.cfg["icl"], "ridge_alphas": self.cfg["baselines"]["ridge_alphas"], **over}

    def icl_model(self, name: str, synth_ratio: float, insample: bool = False, **over) -> ICLDecoder:
        ic = self.icl_cfg(**over)
        path = self.model_dir / f"{name}_sub-{self.s:02d}_seed{self.seed}{'_quick' if self.quick else ''}.pt"
        if path.exists():
            m = ICLDecoder(emb_dim=self.clip.shape[1], **ic).to(self.dev)
            ck = torch.load(path, map_location=self.dev, weights_only=False)
            m.load_state_dict(ck["state"])
            self.train_info[name] = ck["info"]
            log(f"loaded {path.name}")
            return m.eval()
        t0 = time.time()
        log(f"training {name}")
        smp = self.sampler(synth_ratio, seed_offset=int(synth_ratio * 10) + (50 if insample else 0), insample=insample)
        m, info = train_icl(smp, ic, self.dev, self.val_sets, seed=self.seed)
        torch.save({"state": m.state_dict(), "info": info}, path)
        self.train_info[name] = info
        self._t(f"{name}_train", t0)
        return m

    # ------------------------------------------------------------------ held-out data
    def held_out_views(self, enc: EEGEncoder) -> dict[str, dict]:
        """Context pool (all 16,540 training images, rep-averaged) plus test queries in two protocols:
        "avg": each test image averaged over all its repetitions (standard benchmark, 200 queries);
        "rep": queries averaging as many repetitions as a training image has (r, typically 4),
               i.e. the same signal-to-noise as the context and as meta-training (realistic use).
        Gallery: the 200 test images in both."""
        held = self.subs[self.s]
        pe, pimg, px = embed_images(enc, held, self.norm, self.dev)
        te, timg, tx = embed_test(enc, held, self.norm, self.dev)
        pool = {"pool_e": pe, "pool_img": pimg, "pool_x": px, "gal_img": timg}
        views = {"avg": dict(pool, test_e=te, test_img=timg, test_x=tx, q_true=np.arange(len(timg)))}
        if held.test_trials_eeg is not None:
            r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
            qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, self.seed)
            qx = self.norm(qx)
            pos = {int(g): i for i, g in enumerate(timg)}
            views["rep"] = dict(pool, test_e=encode_array(enc, qx, self.dev), test_img=qimg, test_x=qx.astype(np.float16),
                                q_true=np.array([pos[int(i)] for i in qimg]), reps_per_query=r)
        return views

    # ------------------------------------------------------------------ methods
    def predict(self, method: str, k_idx: np.ndarray, view: dict, ctx_v_override=None, enc=None) -> torch.Tensor:
        """Similarity [n_queries, 200] of the held-out test queries to the test gallery."""
        bc = self.cfg["baselines"]
        gal = self.clip[view["gal_img"]]
        q_e = view["test_e"]
        ctx_e = view["pool_e"][torch.as_tensor(k_idx, dtype=torch.long)]
        ctx_v = self.clip[view["pool_img"][k_idx]] if ctx_v_override is None else ctx_v_override
        if method == "zero_shot":
            return similarity(q_e, gal)
        if method == "csls":
            return csls(similarity(q_e, gal), bc["csls_k"])
        if method == "csls_centered":
            return csls_centered(q_e, gal, bc["csls_k"])
        if method == "procrustes_mnn":
            return procrustes_mnn(q_e, gal, bc["csls_k"], bc["procrustes_iters"])
        if method == "knn":
            return similarity(knn_predict(q_e, ctx_e, ctx_v, bc["knn_temps"])[0], gal)
        if method == "ridge":
            return similarity(ridge_predict(q_e, ctx_e, ctx_v, bc["ridge_alphas"])[0], gal)
        if method == "ridge_plain":
            return similarity(ridge_predict(q_e, ctx_e, ctx_v, bc["ridge_alphas"], identity_prior=False)[0], gal)
        if method in ("finetune", "adapter"):
            fn, steps, lr = ((adapt_encoder, bc["finetune_steps"], bc["finetune_lr"]) if method == "finetune"
                             else (adapt_spatial, bc["adapter_steps"], bc["adapter_lr"]))
            # the adaptation depends only on the context, so it is shared by every query protocol
            key = (method, id(enc), tuple(int(i) for i in k_idx), ctx_v_override is None)
            cache = self.__dict__.setdefault("_adapted", {})
            if key not in cache:
                cache[key] = fn(enc, view["pool_x"][k_idx], ctx_v, steps, lr, self.dev, self.seed)[0]
            adapted = cache[key]
            self.last_adapted = adapted
            return similarity(encode_array(adapted, view["test_x"], self.dev), gal)
        if method in self.icl:
            return similarity(icl_predict(self.icl[method], ctx_e, ctx_v, q_e, self.dev), gal)
        raise KeyError(method)

    # ------------------------------------------------------------------ run
    def run(self, experiments=ALL_EXPERIMENTS) -> dict:
        t_start = time.time()
        self.setup()
        self.train_info: dict = {}
        self.enc_info: dict = {}
        self.enc = enc = self.encoder()
        enc_groups = [self.encoder(j) for j in range(len(self.groups))]
        self.build_banks(enc, enc_groups, insample="insample" in experiments)
        del enc_groups
        ic, ev = self.cfg["icl"], self.cfg["eval"]
        self.icl = {"icl": self.icl_model("icl", ic["synth_ratio"])}
        if "synth_ablation" in experiments:
            for r in (0.0, 3.0):
                if r != ic["synth_ratio"]:
                    self.icl[f"icl_synth{int(r)}"] = self.icl_model(f"icl_synth{int(r)}", r)
        if "insample" in experiments:
            self.icl["icl_insample"] = self.icl_model("icl_insample", ic["synth_ratio"], insample=True)
        if "pure" in experiments:
            self.icl["icl_pure"] = self.icl_model("icl_pure", ic["synth_ratio"], ridge_readout=False)
        views = self.held_out_views(enc)
        primary = ev["primary_protocol"] if ev["primary_protocol"] in views else "avg"
        view = views[primary]
        n_pool = len(view["pool_img"])
        ctx_dir = self.out_root / "contexts"
        ks = ev["k_values"]
        res: dict = {"meta": {**self._meta(), "primary_protocol": primary,
                              "reps_per_query": view.get("reps_per_query"), "n_queries": len(view["test_img"])},
                     "secondary": {}}
        gal_true = view["q_true"]

        # ---- E1/E2 main curve, every protocol (the primary one goes to res["main"])
        t0 = time.time()
        methods = ["knn", "ridge", "ridge_plain", "finetune", "adapter"] + list(self.icl)
        sims_k50 = {}
        for p, v in views.items():
            out = {"main": {}, "label_free": {}}
            detail = p == "avg"                     # per-query ranks only for the 200-query protocol
            for m in ("zero_shot", "csls", "csls_centered", "procrustes_mnn"):
                out["label_free"][m] = evaluate_sim(self.predict(m, np.zeros(0, int), v), v["q_true"], detail)
            for k in ks:
                k_idx = context_indices(n_pool, k, self.s, self.seed, ctx_dir, tag=f"{self.dataset}_")
                for m in methods:
                    if k == 0 and m in ("knn", "ridge", "ridge_plain", "finetune", "adapter"):
                        sim = self.predict("zero_shot", k_idx, v)
                    else:
                        sim = self.predict(m, k_idx, v, enc=enc)
                    out["main"].setdefault(m, {})[str(k)] = evaluate_sim(sim, v["q_true"], detail)
                    if p == primary and k == _closest(ks, 50):
                        sims_k50[m] = sim
            if p == primary:
                res.update(out)
            else:
                res["secondary"][p] = out
            log(f"[sub-{self.s:02d} seed {self.seed} {p}] " + _summary(out, ks))
        self._t("eval_main", t0)

        k50 = _closest(ks, 50)
        k50_idx = context_indices(n_pool, k50, self.s, self.seed)

        # ---- E4 forgetting
        if "forgetting" in experiments:
            t0 = time.time()
            old = self.train_ids[:ev["forgetting_old_subjects"]]
            old_tests = []
            for s in old:
                sd = self.subs[s]
                old_tests.append((s, self.norm(np.asarray(sd.test_eeg)), self.clip[sd.test_img]))
            before = zero_shot_on(enc, old_tests, self.dev)
            fr = {"old_subjects": old, "before": before}
            for k in [k for k in ks if k in (25, 100)] or ks[-1:]:
                k_idx = context_indices(n_pool, k, self.s, self.seed)
                entry = {}
                for m in ("finetune", "adapter"):
                    new_acc = evaluate_sim(self.predict(m, k_idx, view, enc=enc), gal_true, False)["top1"]
                    after = zero_shot_on(self.last_adapted, old_tests, self.dev)
                    entry[m] = {"new_subject_top1": new_acc, "old_after": after,
                                "old_drop_mean": float(np.mean([before[s] - after[s] for s in old]))}
                # ICL: weights untouched; re-evaluate old subjects with their own context to confirm
                icl_old = {}
                for s in old:
                    sd = self.subs[s]
                    pe, pimg, _ = embed_images(enc, sd, self.norm, self.dev)
                    te = encode_array(enc, self.norm(np.asarray(sd.test_eeg)), self.dev)
                    ci = context_indices(len(pimg), k, s, self.seed)
                    sim = similarity(icl_predict(self.icl["icl"], pe[ci], self.clip[pimg[ci]], te, self.dev),
                                     self.clip[sd.test_img])
                    icl_old[s] = float((sim.argmax(1) == torch.arange(len(sim))).float().mean())
                new_icl = res["main"]["icl"][str(k)]["top1"]
                entry["icl"] = {"new_subject_top1": new_icl, "old_after": icl_old, "old_before": icl_old,
                                "old_drop_mean": 0.0}
                fr[str(k)] = entry
            res["forgetting"] = fr
            self._t("forgetting", t0)

        # ---- E5 controls
        if "controls" in experiments:
            t0 = time.time()
            ctrl = {}
            ctx_v = self.clip[view["pool_img"][k50_idx]]
            other = self.train_ids[0]
            o_e, o_img, _ = embed_images(enc, self.subs[other], self.norm, self.dev,
                                         img_subset=view["pool_img"][k50_idx])
            noise_x = noise_like(np.asarray(view["test_x"], dtype=np.float32), self.seed)
            noise_view = dict(view, test_e=encode_array(enc, noise_x, self.dev))
            wrong_view = dict(view)
            wrong_e = view["pool_e"].clone()
            wrong_e[torch.as_tensor(k50_idx)] = align(Bank("o", o_e, o_img), view["pool_img"][k50_idx])
            wrong_view["pool_e"] = wrong_e
            for m in ("icl", "ridge"):
                ctrl[m] = {
                    "normal": res["main"][m][str(k50)]["top1"],
                    "C1_shuffled_context": evaluate_sim(self.predict(m, k50_idx, view, shuffled_context(ctx_v, self.seed)), gal_true, False)["top1"],
                    "C2_noise_query": evaluate_sim(self.predict(m, k50_idx, noise_view), gal_true, False)["top1"],
                    "C3_wrong_subject": evaluate_sim(self.predict(m, k50_idx, wrong_view), gal_true, False)["top1"],
                    "C4_permutation": permutation_test(sims_k50[m], gal_true, ev["n_permutations"], self.seed),
                }
            ctrl["zero_shot_C4_permutation"] = permutation_test(similarity(view["test_e"], self.clip[view["gal_img"]]),
                                                                gal_true, ev["n_permutations"], self.seed)
            ctrl["k"] = k50
            ctrl["wrong_subject_source"] = other
            res["controls"] = ctrl
            self._t("controls", t0)

        # ---- E6 brain maps
        if "brainmaps" in experiments:
            t0 = time.time()
            res["brainmaps"] = self.brainmaps(enc, view, k50, k50_idx, gal_true)
            self._t("brainmaps", t0)

        # ---- attention
        if "attention" in experiments and k50 > 0:
            nq = min(200, len(view["test_img"]))
            q_v = self.clip[view["test_img"][:nq]]
            res["attention"] = attention_semantics(self.icl["icl"], view["pool_e"][torch.as_tensor(k50_idx)],
                                                   self.clip[view["pool_img"][k50_idx]], view["test_e"][:nq], q_v,
                                                   self.dev)
            res["attention"]["ctx_images"] = view["pool_img"][k50_idx].tolist()

        res["train"] = {"encoders": self.enc_info, **self.train_info}
        self.timings["total"] = round(time.time() - t_start, 1)
        res["timings"] = self.timings
        return res

    def brainmaps(self, enc, view, k50, k50_idx, gal_true) -> dict:
        windows = self.cfg["eval"]["time_windows_ms"]
        groups = channel_groups(self.ch_names)
        px_ctx = np.asarray(view["pool_x"][k50_idx], dtype=np.float32)
        tx = np.asarray(view["test_x"], dtype=np.float32)

        def run(transform) -> dict:
            v = dict(view)
            v["test_e"] = encode_array(enc, transform(tx), self.dev)
            pe = view["pool_e"].clone()
            if len(k50_idx):
                pe[torch.as_tensor(k50_idx)] = encode_array(enc, transform(px_ctx), self.dev)
            v["pool_e"] = pe
            zero = np.zeros(0, int)
            return {"zero_shot": evaluate_sim(self.predict("zero_shot", zero, v), gal_true, False)["top1"],
                    "icl_k0": evaluate_sim(self.predict("icl", zero, v), gal_true, False)["top1"],
                    f"icl_k{k50}": evaluate_sim(self.predict("icl", k50_idx, v), gal_true, False)["top1"],
                    f"ridge_k{k50}": evaluate_sim(self.predict("ridge", k50_idx, v), gal_true, False)["top1"]}

        out = {"k": k50, "time": {}, "occlusion": {}, "groups": {g: [self.ch_names[i] for i in idx] for g, idx in groups.items()},
               "full": run(lambda x: x)}
        for t0, t1 in windows:
            out["time"][f"{t0}-{t1}"] = run(lambda x, a=t0, b=t1: time_mask(x, self.times, a, b))
        for g, idx in groups.items():
            out["occlusion"][g] = run(lambda x, c=idx: occlude(x, c))
        # single-channel occlusion for topomaps (ICL at k50 and zero-shot)
        out["channel_occlusion"] = {self.ch_names[c]: run(lambda x, c=c: occlude(x, [c]))
                                    for c in range(len(self.ch_names))} if not self.quick else {}
        return out

    def _meta(self) -> dict:
        return {"dataset": self.dataset, "subject": self.s, "seed": self.seed, "quick": self.quick,
                "config_hash": config_hash(self.cfg), "git": git_commit(), "config": self.cfg,
                "device": str(self.dev), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu",
                "train_subjects": self.train_ids, "crossfit_groups": self.groups, "encoder_seed": self.enc_seed,
                "icl_val_subject": self.val_id,
                "ch_names": list(self.ch_names),
                "n_concepts_A": len(self.img_A) // 10, "n_concepts_Btr": len(self.img_Btr) // 10,
                "n_concepts_Bval": len(self.img_Bval) // 10}


def _closest(ks, target):
    return min(ks, key=lambda k: abs(k - target))


def _summary(res, ks) -> str:
    parts = []
    for m in ("zero_shot",):
        parts.append(f"zero={res['label_free'][m]['top1']:.3f}")
    for m in ("ridge", "icl"):
        parts.append(m + ":" + ",".join(f"{k}={res['main'][m][str(k)]['top1']:.3f}" for k in ks))
    return " ".join(parts)


def result_path(out_root: Path, dataset: str, sub: int, seed: int, quick: bool = False) -> Path:
    return Path(out_root) / f"{dataset}_sub-{sub:02d}_seed{seed}{'_quick' if quick else ''}.json"


def run_and_save(dataset: str, sub: int, seed: int, out_root: str | Path = None, experiments=ALL_EXPERIMENTS,
                 quick: bool = False, device=None, force: bool = False, **kw) -> Path:
    out_root = Path(out_root) if out_root else ROOT / "results" / dataset
    p = result_path(out_root, dataset, sub, seed, quick)
    if p.exists() and not force:
        log(f"exists: {p.name}")
        return p
    res = Fold(dataset, sub, seed, out_root, device=device, quick=quick, **kw).run(experiments)
    save_json(res, p)
    log(f"saved {p}")
    return p
