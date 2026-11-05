"""Label-free landmark alignment on the new target's saved encoders: does the Procrustes/SCORE-style
family help now? Transductive: it uses the whole query set and the gallery."""
import sys
import numpy as np, torch, torch.nn.functional as F
from src.baselines.csls import csls, csls_centered, procrustes_mnn
from src.data.unified import fit_channel_norm, load_subject, rep_queries
from src.eval.retrieval import similarity, evaluate_sim
from src.models.eeg_encoder import EEGEncoder, encode_array
from src.utils import ROOT, device as default_device, load_config

cfg = load_config("configs/things_eeg2.yaml", "configs/model.yaml")
ec, ds = cfg["encoder"], cfg["dataset"]
dev = default_device()
parts = []
for b in ("L12_mean", "L16_mean"):
    x = torch.from_numpy(np.load(ROOT / "data/cache/clip_layers/things_eeg2" / f"{b}.npy").astype(np.float32))
    parts.append(F.normalize(x - x[:16540].mean(0, keepdim=True), dim=-1))
T = F.normalize(torch.cat(parts, 1), dim=-1)
for SUB in map(int, sys.argv[1:]):
    subs = {s: load_subject(ds["cache_dir"], s, ds["channels"]) for s in ds["subjects"]}
    norm = fit_channel_norm([subs[s] for s in ds["subjects"] if s != SUB], seed=0)
    held = subs[SUB]
    enc = EEGEncoder(held.n_channels, held.n_times, T.shape[1], **ec).to(dev)
    p = ROOT / "results/explore" / f"sub-{SUB:02d}" / "enc_L12_mean_L16_mean_c_all_e40.pt"
    enc.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["state"])
    enc.eval()
    gal = T[held.test_img]
    r = int(np.median(np.bincount(np.asarray(held.train_img))[np.unique(held.train_img)]))
    qx, qimg = rep_queries(held.test_trials_eeg, held.test_trials_img, r, 0)
    pos = {int(g): i for i, g in enumerate(held.test_img)}
    Q = {"avg": (norm(np.asarray(held.test_eeg, dtype=np.float32)), np.arange(200)),
         "rep": (norm(qx), np.array([pos[int(i)] for i in qimg]))}
    print("sub", SUB, "queries", {n: len(v[0]) for n, v in Q.items()}, "reps", r, flush=True)
    for n, (x, true) in Q.items():
        q = encode_array(enc, x, dev)
        S = similarity(q, gal)
        for name, s in (("cos", S), ("csls", csls(S, 10)), ("csls_centered", csls_centered(q, gal, 10)),
                        ("procrustes_mnn", procrustes_mnn(q, gal, 10, 5))):
            m = evaluate_sim(s, true, detail=False)
            print(f"  {n} {name}: top1 {100 * m['top1']:.2f} top5 {100 * m['top5']:.2f}", flush=True)
