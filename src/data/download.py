"""Download only the files this project needs.

THINGS-EEG2 (OSF): preprocessed EEG zips (node anp5v) and the image set (node y63gw).
Alljoined-1.6M (Hugging Face): preprocessed_eeg/ and stimuli.zip only (never the 136 GB raw).

Usage:
    python -m src.data.download --what things --root data/raw
    python -m src.data.download --what alljoined --root data/raw
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OSF_API = "https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100"
THINGS_EEG_NODE = "anp5v"     # "Preprocessed EEG data"
THINGS_IMG_NODE = "y63gw"     # "Image set"
ALLJOINED_REPO = "Alljoined/Alljoined-1.6M"
ALLJOINED_REVISION = "2596eb5cc116a4d2254370f96549752b5ac8747b"   # the commit the stored results used


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (released automatically when
    it exits; changes no power settings). No-op elsewhere."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def osf_list(node: str) -> list[dict]:
    with urllib.request.urlopen(OSF_API.format(node=node), timeout=60) as r:
        data = json.load(r)["data"]
    return [
        {"name": f["attributes"]["name"], "size": f["attributes"]["size"], "url": f["links"]["download"]}
        for f in data if f["attributes"]["kind"] == "file"
    ]


def fetch(url: str, dest: Path, size: int, retries: int = 5) -> None:
    """Resumable download with size check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        log(f"skip {dest.name} (complete)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as f:
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
            if part.stat().st_size == size:
                part.replace(dest)
                log(f"done {dest.name} ({size / 1e9:.2f} GB)")
                return
            log(f"size mismatch {dest.name}: {part.stat().st_size} vs {size}, retrying")
        except Exception as e:  # network hiccup: resume
            log(f"error {dest.name} attempt {attempt + 1}: {e}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed to download {dest}")


def safe_extract(zpath: Path, out: Path) -> None:
    """Extract a zip, refusing members that escape `out`."""
    out = out.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if not (out / m).resolve().is_relative_to(out):
                raise RuntimeError(f"unsafe path in {zpath.name}: {m}")
        z.extractall(out)


def download_things(root: Path) -> None:
    """Fetch the 63-channel preprocessed release (full scalp; the usual 17
    posterior channels are a subset, selected by name at load time).
    Each zip is extracted and then deleted to save disk."""
    eeg_dir, img_dir = root / "things_eeg2", root / "images" / "things_eeg2"
    files = [f for f in osf_list(THINGS_EEG_NODE) if f["name"].endswith("__63_channels.zip")]

    def one(f: dict) -> None:
        sub = f["name"].split("__")[0]  # sub-01
        out = eeg_dir / sub
        if (out / ".extracted").exists():
            log(f"skip {sub} (extracted)")
            return
        z = eeg_dir / "zips" / f["name"]
        fetch(f["url"], z, f["size"])
        log(f"extract {z.name}")
        out.mkdir(parents=True, exist_ok=True)
        safe_extract(z, out)
        (out / ".extracted").touch()
        z.unlink()

    # OSF throttles each connection (~0.3 MB/s), so fetch several subjects at once.
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(one, sorted(files, key=lambda f: f["name"])))
    download_things_images(root)
    log("THINGS-EEG2 complete")


def download_things_images(root: Path) -> None:
    img_dir = root / "images" / "things_eeg2"
    for f in osf_list(THINGS_IMG_NODE):
        dest = img_dir / f["name"]
        fetch(f["url"], dest, f["size"])
        if dest.suffix == ".zip" and not (img_dir / dest.stem).exists():
            log(f"extract {dest.name}")
            safe_extract(dest, img_dir)
    log("THINGS-EEG2 images complete")


def download_alljoined(root: Path) -> None:
    from huggingface_hub import snapshot_download

    out = root / "alljoined"
    snapshot_download(
        repo_id=ALLJOINED_REPO,
        repo_type="dataset",
        revision=ALLJOINED_REVISION,
        allow_patterns=["preprocessed_eeg/*", "stimuli.zip", "*.md"],
        local_dir=str(out),
        max_workers=4,
    )
    if not (out / "stimuli").exists():
        log("extract stimuli.zip")
        safe_extract(out / "stimuli.zip", out / "stimuli")
    log("Alljoined complete")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["things", "things_images", "alljoined"], required=True)
    ap.add_argument("--root", default="data/raw")
    a = ap.parse_args()
    root = Path(a.root)
    keep_awake()
    {"things": download_things, "things_images": download_things_images,
     "alljoined": download_alljoined}[a.what](root)


if __name__ == "__main__":
    main()
