"""Intermediate ViT-H-14 layers (CLS token and patch mean) for all 16,740 images, as unit vectors."""
import sys, time
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from src.features.clip_extract import read_index
from src.utils import ROOT, load_config

dataset = sys.argv[1] if len(sys.argv) > 1 else "things_eeg2"
LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
import open_clip
mcfg = load_config("configs/model.yaml")["clip"]
model, _, preprocess = open_clip.create_model_and_transforms(mcfg["model"], pretrained=mcfg["pretrained"])
model = model.to("cuda").eval().half()
blocks = model.visual.transformer.resblocks
assert len(blocks) == 32, len(blocks)
store = {}


def hook(name):
    def f(_m, _i, o):
        o = o[0] if isinstance(o, tuple) else o
        store[name] = o
    return f


for L in LAYERS:
    blocks[L - 1].register_forward_hook(hook(L))
root, imgs = read_index(dataset)
out_dir = ROOT / "data" / "cache" / "clip_layers" / dataset
out_dir.mkdir(parents=True, exist_ok=True)
D = model.visual.transformer.width
out = {(L, p): np.lib.format.open_memmap(out_dir / f"L{L}_{p}.npy", "w+", np.float16, (len(imgs), D))
       for L in LAYERS for p in ("cls", "mean")}
bs, t0 = 64, time.time()
load = lambda r: preprocess(Image.open(root / r["file"]).convert("RGB"))
with ThreadPoolExecutor(6) as ex, torch.no_grad():
    for s in range(0, len(imgs), bs):
        batch = torch.stack(list(ex.map(load, imgs[s:s + bs]))).to("cuda").half()
        model.encode_image(batch)
        for L in LAYERS:
            h = store[L]
            if h.shape[0] != len(batch):          # [L, N, D] layout
                h = h.permute(1, 0, 2)
            h = h.float()
            out[L, "cls"][s:s + len(batch)] = F.normalize(h[:, 0], dim=-1).cpu().numpy()
            out[L, "mean"][s:s + len(batch)] = F.normalize(h[:, 1:].mean(1), dim=-1).cpu().numpy()
        if (s // bs) % 25 == 0:
            print(f"{s + len(batch)}/{len(imgs)} [{time.time() - t0:.0f}s]", flush=True)
for a in out.values():
    a.flush()
print("done", D, flush=True)
