"""Label-free candidates on sub-01 with the saved encoders: ensembles, BN re-estimation,
per-subject signal alignment, and retrieval-side hubness corrections. Exploration only:
anything chosen here must be confirmed on other held-out people."""
import copy, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.pipeline import Fold
from src.eval.retrieval import similarity, evaluate_sim
from src.models.eeg_encoder import encode_array
from src.train.train_encoder import average_images
from src.baselines.csls import csls
from src.utils import ROOT

SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 1
f = Fold("things_eeg2", SUB, 0, ROOT / "results" / "things_eeg2")
f.setup()
f.enc_info, f.train_info = {}, {}
enc = f.encoder()
groups = [f.encoder(g) for g in range(3)]
views = f.held_out_views(enc)
dev = f.dev
t0 = time.time()
print("device", dev, torch.cuda.get_device_name(dev), flush=True)

pool_x = np.asarray(views["avg"]["pool_x"], dtype=np.float32)
gal_all = f.clip[views["avg"]["gal_img"]]
gal = F.normalize(gal_all.float(), dim=-1)
train_mean = F.normalize(f.clip[:16540].float(), dim=-1).mean(0)
gal_c = F.normalize(gal - train_mean, dim=-1)
Q = {n: (np.asarray(views[n]["test_x"], dtype=np.float32), views[n]["q_true"]) for n in ("avg", "rep")}


def sinkhorn(sim, tau=0.02, iters=60):
    logK = sim.double().to(dev) / tau
    for _ in range(iters):
        logK = logK - torch.logsumexp(logK, 1, keepdim=True) - np.log(logK.shape[0])
        logK = logK - torch.logsumexp(logK, 0, keepdim=True) - np.log(logK.shape[1])
    return logK.float().cpu()


def bank_csls(q, g, bank, k=10):
    """Inductive hubness correction: gallery hubness measured on the person's unlabelled pool,
    so it works one query at a time (plain CSLS needs the whole query set)."""
    sim = q @ g.t()
    r_q = sim.topk(k, dim=1).values.mean(1, keepdim=True)
    r_g = (g.to(dev) @ bank.to(dev).t()).topk(k, dim=1).values.mean(1).cpu()[None]
    return 2 * sim - r_q - r_g


def report(name, q_of, bank):
    """q_of(protocol) -> unit query embeddings on CPU. bank: unit pool embeddings on CPU."""
    row = [f"{name:<22}"]
    for n in ("avg", "rep"):
        q, true = q_of(n), Q[n][1]
        qc = F.normalize(q - bank.mean(0, keepdim=True), dim=-1)
        S = q @ gal.t()
        res = dict(cos=S, csls=csls(S, 10), bank=bank_csls(q, gal, bank), sink=sinkhorn(S),
                   ccos=qc @ gal_c.t(), ccsls=csls(qc @ gal_c.t(), 10))
        row.append(" ".join(f"{k}={100 * evaluate_sim(v, true, detail=False)['top1']:5.2f}" for k, v in res.items()))
    print(row[0], "| AVG", row[1], "| REP", row[2], f"[{time.time() - t0:.0f}s]", flush=True)


def embedder(model, tf=lambda x: x):
    cache = {}
    def q_of(n):
        if n not in cache:
            cache[n] = encode_array(model, tf(Q[n][0]), dev)
        return cache[n]
    return q_of, encode_array(model, tf(pool_x), dev)


def adabn(model, x_iter):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats(); mod.momentum = None; mod.train()
    with torch.no_grad():
        for s in range(0, len(x_iter), 1024):
            m(torch.as_tensor(x_iter[s:s + 1024], dtype=torch.float32, device=dev))
    return m.eval()


q, b = embedder(enc); report("base", q, b)

parts = [embedder(m) for m in [enc] + groups]
qe = {n: F.normalize(sum(p[0](n) for p in parts), dim=-1) for n in Q}
report("ensemble_4", lambda n: qe[n], F.normalize(sum(p[1] for p in parts), dim=-1))

q, b = embedder(adabn(enc, pool_x)); report("adabn_pool", q, b)
bn_t = {n: adabn(enc, Q[n][0]) for n in Q}
qt = {n: encode_array(bn_t[n], Q[n][0], dev) for n in Q}
report("adabn_queries(transd)", lambda n: qt[n], b)

mu, sd = pool_x.mean((0, 2), keepdims=True), pool_x.std((0, 2), keepdims=True)
zs = lambda x: (x - mu) / sd
print("per-channel pool std range after global norm: %.3f-%.3f" % (sd.min(), sd.max()), flush=True)
q, b = embedder(enc, zs); report("zscore_subject", q, b)


def cov(x, n=4000):
    x = x[np.random.default_rng(0).permutation(len(x))[:n]]
    x = torch.as_tensor(x, device=dev, dtype=torch.float64).permute(0, 2, 1).reshape(-1, x.shape[1])
    x = x - x.mean(0)
    return x.T @ x / len(x)


def mpow(C, p):
    w, V = torch.linalg.eigh(C)
    w = w.clamp(min=w.max() * 1e-6)
    return (V * w ** p) @ V.T


ref = 0
for s in f.train_ids:
    xs, _, _ = average_images(f.subs[s], np.arange(0, 16540, 4))
    ref = ref + cov(f.norm(xs))
ref = ref / len(f.train_ids)
Rs = cov(pool_x)
print("cov distance subject vs ref (rel fro): %.3f" % ((Rs - ref).norm() / ref.norm()).item(), flush=True)
A = (mpow(ref, 0.5) @ mpow(Rs, -0.5)).float()
ea = lambda x: (A @ torch.as_tensor(x, device=dev, dtype=torch.float32)).cpu().numpy()
q, b = embedder(enc, ea); report("EA_test_time", q, b)

q, b = embedder(adabn(enc, zs(pool_x)), zs); report("zscore+adabn", q, b)
q, b = embedder(adabn(enc, ea(pool_x)), ea); report("EA+adabn", q, b)

parts = [embedder(adabn(m, pool_x)) for m in [enc] + groups]
qe2 = {n: F.normalize(sum(p[0](n) for p in parts), dim=-1) for n in Q}
report("ensemble+adabn", lambda n: qe2[n], F.normalize(sum(p[1] for p in parts), dim=-1))
print("done", flush=True)
