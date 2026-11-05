"""Which ViT-H-14 layer should the encoder target? Nested selection, so the test set never picks:
train on 8 subjects, score on a 9th (validation person) on unseen concepts, and only report the
held-out person's test accuracy alongside."""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
from src.baselines.csls import csls
from src.data.unified import concept_split, fit_channel_norm, images_of_concepts, load_subject, rep_queries
from src.eval.retrieval import similarity, evaluate_sim
from src.features.clip_extract import load_clip
from src.models.eeg_encoder import encode_array
from src.train.train_encoder import average_images, train_encoder
from src.utils import ROOT, device as default_device, load_config, seed_everything

SUB = int(sys.argv[1])
EPOCHS = int(sys.argv[2])
NAMES = sys.argv[3:]
cfg = load_config("configs/things_eeg2.yaml", "configs/model.yaml")
ec, ds = cfg["encoder"], cfg["dataset"]
dev = default_device()
A, B = concept_split(0, ec["concept_frac_A"])
img_A, img_B = images_of_concepts(A), images_of_concepts(B)
out_dir = ROOT / "results" / "explore" / f"sub-{SUB:02d}" / "layers"
out_dir.mkdir(parents=True, exist_ok=True)
subs = {s: load_subject(ds["cache_dir"], s, ds["channels"]) for s in ds["subjects"]}
train_ids = [s for s in ds["subjects"] if s != SUB]
val_id = train_ids[-1]
fit_ids = train_ids[:-1]
norm = fit_channel_norm([subs[s] for s in fit_ids], seed=0)
held = subs[SUB]
r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, 0)
pos = {int(g): i for i, g in enumerate(held.test_img)}
Q = {"avg": (norm(np.asarray(held.test_eeg, dtype=np.float32)), np.arange(200)),
     "rep": (norm(qx), np.array([pos[int(i)] for i in qimg]))}
vx, vimg, _ = average_images(subs[val_id], img_B)
vx = norm(vx)


def target(name):
    if name == "final":
        return torch.from_numpy(load_clip("things_eeg2")).float()
    # name: L12_mean[+L16_mean][~c | ~p256 | ~w256]  c=centre, pN=PCA, wN=PCA whitened. Fitted on training images only.
    base, _, post = name.partition("~")
    parts = []
    for b in base.split("+"):
        arr = np.load(ROOT / "data" / "cache" / "clip_layers" / "things_eeg2" / f"{b}.npy")
        x = torch.from_numpy(arr.astype(np.float32)).to(dev)
        if post:
            x = x - x[:16540].mean(0, keepdim=True)
        parts.append(F.normalize(x, dim=-1))
    x = torch.cat(parts, 1)
    if post[:1] in ("p", "w"):
        d = int(post[1:])
        u, s, vh = torch.linalg.svd(x[:16540].double(), full_matrices=False)
        x = x.double() @ vh[:d].T
        if post[0] == "w":
            x = x / (s[:d] / np.sqrt(16540))
        x = x.float()
    return F.normalize(x, dim=-1).cpu()


def val_score(enc, t):
    e = encode_array(enc, vx, dev)
    v = F.normalize(t[vimg], dim=-1)
    rng = np.random.default_rng(0)
    accs = []
    for _ in range(20):
        i = rng.permutation(len(e))[:200]
        accs.append(evaluate_sim(similarity(e[i], v[i]), np.arange(200), detail=False)["top1"])
    return 100 * float(np.mean(accs))


for name in NAMES:
    path = out_dir / f"{name}_e{EPOCHS}.json"
    if path.exists():
        print(name, "already done", flush=True)
        continue
    t0 = time.time()
    seed_everything(0)
    t = target(name)
    enc, info = train_encoder([subs[s] for s in fit_ids], t, norm, ec, 0, dev, allowed_img=img_A, epochs=EPOCHS,
                              verbose=False)
    gal = F.normalize(t[held.test_img], dim=-1)
    res = dict(layer=name, val_person=val_score(enc, t))
    for n, (x, true) in Q.items():
        S = similarity(encode_array(enc, x, dev), gal)
        res[f"{n}_cos"] = 100 * evaluate_sim(S, true, detail=False)["top1"]
        res[f"{n}_csls"] = 100 * evaluate_sim(csls(S, 10), true, detail=False)["top1"]
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(path, "w"), indent=1)
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
print("done", flush=True)
