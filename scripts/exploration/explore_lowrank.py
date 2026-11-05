"""Identity-initialised low-rank channel adapter x + U V^T x in front of a frozen encoder, fitted on
k labelled images. Few parameters (2 x channels x rank), so it may survive small k. Accuracy is read at
several steps: a hindsight upper bound on one person."""
import copy, itertools, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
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
for p in enc.parameters():
    p.requires_grad_(False)
enc.eval()
pool_x = torch.as_tensor(np.asarray(views["avg"]["pool_x"], dtype=np.float32), device=dev)
pool_img = views["avg"]["pool_img"]
clip = F.normalize(f.clip.float(), dim=-1).to(dev)
gal = clip[views["avg"]["gal_img"]].cpu()
Q = {n: (np.asarray(views[n]["test_x"], dtype=np.float32), views[n]["q_true"]) for n in ("avg", "rep")}
CHECK = (10, 25, 50, 100, 300)
BS = 256
t0 = time.time()


class Adapted(nn.Module):
    def __init__(self, C, r):
        super().__init__()
        self.U = nn.Parameter(torch.randn(C, r) * 0.01)
        self.V = nn.Parameter(torch.zeros(C, r))

    def forward(self, x):
        h = x + self.U @ (self.V.t() @ x)
        return enc(h)


def score(m):
    return {n: 100 * evaluate_sim(similarity(encode_array(m, x, dev), gal), true, detail=False)["top1"]
            for n, (x, true) in Q.items()}


def run(r, lr, k, draw):
    torch.manual_seed(draw)
    m = Adapted(pool_x.shape[1], r).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    g = np.random.default_rng(1000 * draw + k)
    idx = torch.as_tensor(g.permutation(len(pool_x))[:k], device=dev)
    bank = clip[:16540][torch.as_tensor(g.permutation(16540)[:2000], device=dev)]
    gt = torch.Generator(device=dev).manual_seed(draw)
    scale = enc.logit_scale.exp().detach().clamp(max=100)
    curve = {}
    for step in range(1, max(CHECK) + 1):
        b = idx if k <= BS else idx[torch.randperm(k, generator=gt, device=dev)[:BS]]
        z = F.normalize(m(pool_x[b]), dim=-1)
        v = clip[torch.as_tensor(pool_img[b.cpu().numpy()], device=dev)]
        loss = F.cross_entropy(scale * z @ torch.cat([v, bank]).t(), torch.arange(len(b), device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in CHECK:
            curve[step] = score(m)
    return curve


print("base", score(enc), flush=True)
for r, lr, k in itertools.product((2, 8), (3e-4, 1e-3, 3e-3), (50, 200, 1000)):
    cs = [run(r, lr, k, d) for d in range(2)]
    print(f"rank={r} lr={lr:<7g} k={k:<5} " + " ".join(
        f"s{s}: {np.mean([c[s]['avg'] for c in cs]):5.1f}/{np.mean([c[s]['rep'] for c in cs]):5.2f}" for s in CHECK) +
        f" [{time.time() - t0:.0f}s]", flush=True)
print("done", flush=True)
