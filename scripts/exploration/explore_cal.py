"""Calibration curve on the better target: does labelled data help now? Ridge alpha is an oracle (hindsight
upper bound); fine-tune uses its own early stopping on a split of the context, so it is honest."""
import copy, json, sys, time
import numpy as np, torch, torch.nn.functional as F
from src.baselines.csls import csls
from src.baselines.finetune import adapt_encoder
from src.data.unified import concept_split, fit_channel_norm, images_of_concepts, load_subject, rep_queries
from src.eval.retrieval import similarity, evaluate_sim
from src.models.adapter import make_finetune
from src.models.eeg_encoder import EEGEncoder, encode_array
from src.train.train_encoder import average_images, train_encoder
from src.utils import ROOT, device as default_device, load_config, seed_everything

SUB, TARGET, CONCEPTS, EPOCHS = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
import os
DS = os.environ.get("EXP_DS", "things_eeg2")
cfg = load_config(f"configs/{DS}.yaml", "configs/model.yaml")
ec, ds = cfg["encoder"], cfg["dataset"]
dev = default_device()
t0 = time.time()
subs = {s: load_subject(ds["cache_dir"], s, ds["channels"]) for s in ds["subjects"]}
train_ids = [s for s in ds["subjects"] if s != SUB]
norm = fit_channel_norm([subs[s] for s in train_ids], seed=0)
held = subs[SUB]


def target(name):
    base, _, post = name.partition("~")
    parts = []
    for b in base.split("+"):
        arr = np.load(ROOT / "data" / "cache" / "clip_layers" / "things_eeg2" / f"{b}.npy")
        x = torch.from_numpy(arr.astype(np.float32)).to(dev)
        if post:
            x = x - x[:16540].mean(0, keepdim=True)
        parts.append(F.normalize(x, dim=-1))
    return F.normalize(torch.cat(parts, 1), dim=-1).cpu()


T = target(TARGET)
path = ROOT / "results" / "explore" / (DS if DS != "things_eeg2" else "") / f"sub-{SUB:02d}" / f"enc_{TARGET.replace('+', '_').replace('~', '_')}_{CONCEPTS}_e{EPOCHS}.pt"
path.parent.mkdir(parents=True, exist_ok=True)
C, D = held.n_channels, T.shape[1]
if path.exists():
    enc = EEGEncoder(C, held.n_times, D, **ec).to(dev)
    enc.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["state"])
    enc.eval()
else:
    seed_everything(0)
    A, _ = concept_split(0, ec["concept_frac_A"])
    enc, info = train_encoder([subs[s] for s in train_ids], T, norm, ec, 0, dev,
                              allowed_img=images_of_concepts(A) if CONCEPTS == "A" else None, epochs=EPOCHS, verbose=False)
    torch.save({"state": enc.state_dict(), "info": info}, path)
print(f"encoder ready [{time.time() - t0:.0f}s]", flush=True)

px, pimg, _ = average_images(held)
px = norm(px)
r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, 0)
pos = {int(g): i for i, g in enumerate(held.test_img)}
Q = {"avg": (norm(np.asarray(held.test_eeg, dtype=np.float32)), np.arange(200)),
     "rep": (norm(qx), np.array([pos[int(i)] for i in qimg]))}
gal = T[held.test_img]
pool_v = T[pimg]


def bank_csls(q, bank, k=10):
    sim = q @ gal.t()
    r_q = sim.topk(k, dim=1).values.mean(1, keepdim=True)
    r_g = (gal.to(dev) @ bank.to(dev).t()).topk(k, dim=1).values.mean(1).cpu()[None]
    return 2 * sim - r_q - r_g


def scores(model):
    bank = encode_array(model, px, dev)
    out = {}
    for n, (x, true) in Q.items():
        q = encode_array(model, x, dev)
        S = similarity(q, gal)
        for name, s in (("cos", S), ("csls", csls(S, 10)), ("bank", bank_csls(q, bank))):
            out[f"{n}_{name}"] = 100 * evaluate_sim(s, true, detail=False)["top1"]
    return out


base = scores(enc)
print("zero-shot", {k: round(v, 2) for k, v in base.items()}, f"[{time.time() - t0:.0f}s]", flush=True)
res = {"subject": SUB, "target": TARGET, "concepts": CONCEPTS, "epochs": EPOCHS, "zero_shot": base, "curve": []}

if "controls" in sys.argv:
    bc = cfg["baselines"]
    other = subs[train_ids[0]]
    oq = norm(np.asarray(other.test_eeg, dtype=np.float32))
    opos = {int(g): i for i, g in enumerate(other.test_img)}
    otrue = np.array([opos[int(i)] for i in held.test_img])
    ogal = T[other.test_img]

    def on_other(model):
        return 100 * evaluate_sim(similarity(encode_array(model, oq, dev), ogal), np.arange(200), detail=False)["top1"]

    print("other person", train_ids[0], "before adapting (in training set):", round(on_other(enc), 2), flush=True)
    for k in (1000, 5000):
        i = np.sort(np.random.default_rng(0).permutation(len(px))[:k])
        m, _ = adapt_encoder(enc, px[i], pool_v[i], bc["finetune_steps"], bc["finetune_lr"], dev, 0, make=make_finetune)
        print(f"k={k} true labels", {a: round(b, 2) for a, b in scores(m).items()}, "| on other person", round(on_other(m), 2), flush=True)
        shuf = pool_v[i][torch.as_tensor(np.random.default_rng(1).permutation(k))]
        m, _ = adapt_encoder(enc, px[i], shuf, bc["finetune_steps"], bc["finetune_lr"], dev, 0, make=make_finetune)
        print(f"k={k} SHUFFLED labels", {a: round(b, 2) for a, b in scores(m).items()}, flush=True)
    for k, steps, lr in ((200, 100, 3e-4), (200, 300, 1e-4), (200, 300, 3e-4), (1000, 100, 3e-4), (1000, 300, 1e-4),
                         (1000, 300, 3e-4), (2000, 300, 1e-4), (2000, 300, 3e-4)):
        i = np.sort(np.random.default_rng(0).permutation(len(px))[:k])
        m, info = adapt_encoder(enc, px[i], pool_v[i], steps, lr, dev, 0, make=make_finetune)
        print(f"k={k} steps={steps} lr={lr:g} stop={info['steps']}", {a: round(b, 2) for a, b in scores(m).items()},
              f"[{time.time() - t0:.0f}s]", flush=True)
    sys.exit(0)

pe = encode_array(enc, px, dev).double().to(dev)
pv = pool_v.double().to(dev)
qe = {n: encode_array(enc, Q[n][0], dev).double().to(dev) for n in Q}
ALPHAS = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
print("-- ridge identity-prior, oracle alpha: avg/rep top-1", flush=True)
for k in (50, 200, 1000, 5000, len(pe)):
    best = {n: 0.0 for n in Q}
    for a in ALPHAS:
        acc = {n: [] for n in Q}
        for d in range(3 if k < len(pe) else 1):
            i = torch.as_tensor(np.random.default_rng(d).permutation(len(pe))[:k], device=dev)
            E, Y = pe[i], pv[i] - pe[i]
            W = torch.linalg.solve(E.T @ E + a * torch.eye(D, dtype=E.dtype, device=dev), E.T @ Y)
            for n in Q:
                pred = (qe[n] + qe[n] @ W).float().cpu()
                acc[n].append(100 * evaluate_sim(similarity(pred, gal), Q[n][1], detail=False)["top1"])
        for n in Q:
            best[n] = max(best[n], float(np.mean(acc[n])))
    res["curve"].append(dict(method="ridge_oracle", k=k, **best))
    print(k, {n: round(v, 2) for n, v in best.items()}, f"[{time.time() - t0:.0f}s]", flush=True)

print("-- fine-tune, whole encoder, own early stopping: all scores", flush=True)
bc = cfg["baselines"]
for k in (25, 50, 100, 200, 500, 1000, 2000, 5000):
    draws = 3 if k <= 1000 else 1
    acc = []
    for d in range(draws):
        i = np.sort(np.random.default_rng(d).permutation(len(px))[:k])
        m, _ = adapt_encoder(enc, px[i], pool_v[i], bc["finetune_steps"], bc["finetune_lr"], dev, d, make=make_finetune)
        acc.append(scores(m))
    mean = {key: float(np.mean([a[key] for a in acc])) for key in acc[0]}
    res["curve"].append(dict(method="finetune", k=k, draws=draws, **mean))
    print(k, {a: round(b, 2) for a, b in mean.items()}, f"[{time.time() - t0:.0f}s]", flush=True)
json.dump(res, open(path.with_suffix(".cal.json"), "w"), indent=1)
print("done", flush=True)
