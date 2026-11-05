"""Does the zero-calibration starting point improve with better training? Retrain the
all-subjects encoder for held-out sub-XX under variants and score it on the test queries.
Per-subject alignment uses only that person's unlabelled EEG, so it needs no labels."""
import dataclasses, json, sys, time
import numpy as np, torch, torch.nn.functional as F
from src.data.unified import ChannelNorm, concept_split, fit_channel_norm, images_of_concepts, load_subject, rep_queries
from src.eval.retrieval import similarity, evaluate_sim
from src.baselines.csls import csls
from src.features.clip_extract import load_clip
from src.models.eeg_encoder import encode_array
from src.train.train_encoder import train_encoder
from src.utils import ROOT, device as default_device, load_config, seed_everything

SUB = int(sys.argv[1])
VARIANTS = sys.argv[2:]
cfg = load_config("configs/things_eeg2.yaml", "configs/model.yaml")
ec, ds = cfg["encoder"], cfg["dataset"]
dev = default_device()
clip = torch.from_numpy(load_clip("things_eeg2"))
A, _ = concept_split(0, ec["concept_frac_A"])
img_A = images_of_concepts(A)
out_dir = ROOT / "results" / "explore" / f"sub-{SUB:02d}"
out_dir.mkdir(parents=True, exist_ok=True)


def cov(x, n=4000):
    x = np.asarray(x[np.sort(np.random.default_rng(0).permutation(len(x))[:n])], dtype=np.float32)
    x = torch.as_tensor(x, device=dev, dtype=torch.float64).permute(0, 2, 1).reshape(-1, x.shape[1])
    x = x - x.mean(0)
    return x.T @ x / len(x)


def inv_sqrt(C):
    w, V = torch.linalg.eigh(C)
    w = w.clamp(min=w.max() * 1e-6)
    return ((V * w ** -0.5) @ V.T).float()


def transform_for(sd, kind, norm):
    """Function x -> x' for one person, fitted on that person's unlabelled training EEG."""
    if kind == "global":
        return norm
    if kind == "zscore":
        sub = np.asarray(sd.train_eeg[::8], dtype=np.float32)
        mu, s = sub.mean((0, 2), keepdims=True), sub.std((0, 2), keepdims=True)
        return lambda x: (np.asarray(x, dtype=np.float32) - mu) / s
    if kind == "ea":
        P = inv_sqrt(cov(sd.train_eeg))
        def f(x):
            x = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)
            return torch.cat([(P @ x[i:i + 4096]).cpu() for i in range(0, len(x), 4096)]).numpy()
        return f
    raise KeyError(kind)


def evaluate(enc, held, tf):
    gal = F.normalize(clip[held.test_img].float(), dim=-1)
    r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
    qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, 0)
    pos = {int(g): i for i, g in enumerate(held.test_img)}
    Q = {"avg": (held.test_eeg, np.arange(200)), "rep": (qx, np.array([pos[int(i)] for i in qimg]))}
    res = {}
    for n, (x, true) in Q.items():
        S = similarity(encode_array(enc, tf(x), dev), gal)
        for name, s in (("cos", S), ("csls", csls(S, 10))):
            m = evaluate_sim(s, true, detail=False)
            res[f"{n}_{name}_top1"], res[f"{n}_{name}_top5"] = 100 * m["top1"], 100 * m["top5"]
    return res


V = {  # name: (align, channels, concepts)
    "base": ("global", "all", "A"),
    "allconcepts": ("global", "all", "all"),
    "post17": ("global", "posterior17", "A"),
    "zscore": ("zscore", "all", "A"),
    "ea": ("ea", "all", "A"),
    "post17_all": ("global", "posterior17", "all"),
    "ea_all": ("ea", "all", "all"),
    "zscore_all": ("zscore", "all", "all"),
}
for name in VARIANTS:
    align, channels, concepts = V[name]
    path = out_dir / f"{name}.json"
    if path.exists():
        print(name, "already done", json.load(open(path)), flush=True)
        continue
    t0 = time.time()
    seed_everything(0)
    subs = {s: load_subject(ds["cache_dir"], s, channels) for s in ds["subjects"]}
    train_ids = [s for s in ds["subjects"] if s != SUB]
    norm = fit_channel_norm([subs[s] for s in train_ids], seed=0)
    train = []
    for s in train_ids:
        tf = transform_for(subs[s], align, norm)
        if align == "global":
            train.append(subs[s])
        else:
            train.append(dataclasses.replace(subs[s], train_eeg=tf(subs[s].train_eeg).astype(np.float16)))
    use_norm = norm if align == "global" else ChannelNorm(np.zeros_like(norm.mean), np.ones_like(norm.std))
    enc, info = train_encoder(train, clip, use_norm, ec, 0, dev, allowed_img=img_A if concepts == "A" else None,
                              verbose=False)
    res = evaluate(enc, subs[SUB], transform_for(subs[SUB], align, norm))
    res.update(variant=name, seconds=round(time.time() - t0), n_pairs=info["n_pairs"],
               final_val=info["history"][-1].get("val_top1_chunk"))
    json.dump(res, open(path, "w"), indent=1)
    torch.save({"state": enc.state_dict(), "info": info}, out_dir / f"enc_{name}.pt")
    print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
print("done", flush=True)
