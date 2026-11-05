"""Where does labelled calibration gain live? Layer x lr x k x negatives on the saved encoder.
Accuracy is read at several steps, so these are hindsight upper bounds on one person.
Settings chosen here must be fixed and confirmed on other held-out people."""
import copy, itertools, json, sys, time
import numpy as np, torch, torch.nn.functional as F
from src.pipeline import Fold
from src.eval.retrieval import similarity, evaluate_sim
from src.models.eeg_encoder import encode_array
from src.utils import ROOT

SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 1
f = Fold("things_eeg2", SUB, 0, ROOT / "results" / "things_eeg2")
f.setup()
f.enc_info, f.train_info = {}, {}
enc = f.encoder()
views = f.held_out_views(enc)
dev = f.dev
pool_x = torch.as_tensor(np.asarray(views["avg"]["pool_x"], dtype=np.float32), device=dev)
pool_img = views["avg"]["pool_img"]
clip = F.normalize(f.clip.float(), dim=-1).to(dev)
pool_v = clip[pool_img]
gal = clip[views["avg"]["gal_img"]].cpu()
Q = {n: (np.asarray(views[n]["test_x"], dtype=np.float32), views[n]["q_true"]) for n in ("avg", "rep")}
LAYERS = {"proj": ("proj",), "spatial": ("spatial",), "spatial+post": ("spatial", "post"),
          "all": ("temporal", "spatial", "post", "proj")}
CHECK = (50, 100, 300, 1000)
BS = 256
out = open(ROOT / "logs" / f"explore_ft_s{SUB:02d}.jsonl", "w")
t0 = time.time()


def score(m):
    res = {}
    for n, (x, true) in Q.items():
        res[n] = 100 * evaluate_sim(similarity(encode_array(m, x, dev), gal), true, detail=False)["top1"]
    return res


def nce(z, y_idx, cand, scale):
    return F.cross_entropy(scale * F.normalize(z, dim=-1) @ cand.t(), y_idx)


def run(layers, lr, k, neg, draw, dropout=False, l2sp=0.0):
    m = copy.deepcopy(enc)
    for p in m.parameters():
        p.requires_grad_(False)
    for name in LAYERS[layers]:
        for p in getattr(m, name).parameters():
            p.requires_grad_(True)
    ref = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    g = np.random.default_rng(1000 * draw + k)
    idx = torch.as_tensor(g.permutation(len(pool_x))[:k], device=dev)
    # distractors never include the 200 test images (clip[:16540] are training images only)
    bank = clip[:16540][torch.as_tensor(g.permutation(16540)[:neg], device=dev)] if neg else None
    gt = torch.Generator(device=dev).manual_seed(draw)
    scale = enc.logit_scale.exp().detach().clamp(max=100)
    curve = {}
    for step in range(1, max(CHECK) + 1):
        m.eval()
        if dropout:
            m.post.train()
        b = idx if k <= BS else idx[torch.randperm(k, generator=gt, device=dev)[:BS]]
        z, v = m(pool_x[b]), clip[torch.as_tensor(pool_img[b.cpu().numpy()], device=dev)]
        n = len(b)
        cand = v if bank is None else torch.cat([v, bank])
        loss = nce(z, torch.arange(n, device=dev), cand, scale)
        if bank is None:
            loss = 0.5 * (loss + F.cross_entropy(scale * v @ F.normalize(z, dim=-1).t(), torch.arange(n, device=dev)))
        if l2sp:
            loss = loss + l2sp * sum(((p - ref[n_]) ** 2).sum() for n_, p in m.named_parameters() if p.requires_grad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in CHECK:
            curve[step] = score(m)
    return curve


base = score(enc)
print("device", torch.cuda.get_device_name(dev), "base", base, flush=True)
grid = list(itertools.product(LAYERS, (1e-4, 3e-4, 1e-3), (50, 200, 1000), (0, 2000)))
print(len(grid), "runs", flush=True)
for layers, lr, k, neg in grid:
    c = run(layers, lr, k, neg, 0)
    rec = dict(layers=layers, lr=lr, k=k, neg=neg, curve=c)
    out.write(json.dumps(rec) + "\n"); out.flush()
    best = {n: max(c[s][n] for s in CHECK) for n in Q}
    print(f"{layers:<13} lr={lr:<7g} k={k:<5} neg={neg:<5} " +
          " ".join(f"s{s}: {c[s]['avg']:5.1f}/{c[s]['rep']:5.2f}" for s in CHECK) +
          f"  [{time.time() - t0:.0f}s]", flush=True)
print("done", flush=True)
