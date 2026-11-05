"""How much calibration gain exists on the held-out person? Oracle alpha (chosen with
hindsight on the test queries, so an upper bound), any k, in embedding space, vs fine-tune."""
import time
import numpy as np, torch, torch.nn.functional as F
from src.pipeline import Fold
from src.eval.retrieval import similarity, evaluate_sim
from src.utils import ROOT

f = Fold("things_eeg2", 1, 0, ROOT / "results" / "things_eeg2")
f.setup()
f.enc_info, f.train_info = {}, {}
enc = f.encoder()
views = f.held_out_views(enc)
dev = f.dev
t0 = time.time()
print("setup done, solving on", dev, flush=True)
clip = f.clip.double()
gal_img = views["avg"]["gal_img"]
pool_e = views["avg"]["pool_e"].double().to(dev)
pool_img = views["avg"]["pool_img"]
pool_v = clip[pool_img].to(dev)
gal = clip[gal_img]
print("pool", pool_e.shape, "cos(e,v) own image %.3f" % (F.normalize(pool_e, dim=-1) * pool_v).sum(1).mean().item(),
      "mean-v norm %.3f" % pool_v.mean(0).norm().item())


def acc(pred, name):
    v = views[name]
    return evaluate_sim(similarity(pred.float().cpu(), gal.float()), v["q_true"], detail=False)["top1"]


base = {n: acc(views[n]["test_e"].double(), n) for n in ("avg", "rep")}
print("zero-shot", base, flush=True)
Q = {n: views[n]["test_e"].double().to(dev) for n in ("avg", "rep")}
ALPHAS = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
KS = [25, 50, 100, 200, 500, 1000, 2000, 5000, 16540]


def primal(E, Y, a):
    return torch.linalg.solve(E.T @ E + a * torch.eye(E.shape[1], dtype=E.dtype, device=E.device), E.T @ Y)


v_mean = pool_v.mean(0)
for label in ("identity-prior", "plain-centered"):
    print(f"\n== {label}: oracle-alpha top-1 % (mean over context draws; alpha in brackets)")
    print("%7s %16s %16s" % ("k", "avg", "rep"))
    for k in KS:
        draws = 3 if k < 16540 else 1
        res = {n: {a: [] for a in ALPHAS} for n in ("avg", "rep")}
        for d in range(draws):
            idx = np.random.default_rng(d).permutation(len(pool_e))[:k]
            E, V = pool_e[idx], pool_v[idx]
            if label == "identity-prior":
                Y, mu_e = V - E, 0
            else:
                mu_e = E.mean(0); Y = V - v_mean
                E = E - mu_e
            for a in ALPHAS:
                W = primal(E, Y, a)
                for n in ("avg", "rep"):
                    q = Q[n]
                    pred = q + q @ W if label == "identity-prior" else (q - mu_e) @ W + v_mean
                    # retrieval against the centred gallery for the centred variant is equivalent up to the mean
                    res[n][a].append(acc(pred, n))
        row = []
        for n in ("avg", "rep"):
            m = {a: float(np.mean(x)) for a, x in res[n].items()}
            b = max(m, key=m.get)
            row.append("%5.2f (a=%g)" % (100 * m[b], b))
        print("%7d %16s %16s  [%.0fs]" % (k, *row, time.time() - t0), flush=True)

print("\n== fine-tune (100 steps, lr from config): top-1 %")
for k in (50, 200, 1000, 5000):
    idx = np.sort(np.random.default_rng(0).permutation(len(pool_e))[:k])
    out = {}
    for n in ("avg", "rep"):
        out[n] = evaluate_sim(f.predict("finetune", idx, views[n], enc=enc), views[n]["q_true"], detail=False)["top1"]
    print(k, {a: round(100 * b, 2) for a, b in out.items()}, "[%.0fs]" % (time.time() - t0), flush=True)

print("\n== cosine of embeddings to own vs other image, per protocol")
for n in ("avg", "rep"):
    q = F.normalize(views[n]["test_e"], dim=-1).double()
    S = q @ gal.T
    own = S[np.arange(len(q)), views[n]["q_true"]].mean().item()
    print(n, "own %.4f others %.4f" % (own, ((S.sum(1) - S[np.arange(len(q)), views[n]["q_true"]]) / 199).mean().item()))
