"""Check every Alljoined file we use against the checksum Hugging Face publishes for it,
and re-download (plain resumable HTTP) any file that is missing or does not match.

Needed because the hub client can leave a full-length file with unwritten gaps when a
transfer stalls. Status: logs/verify_alljoined.json.

Usage: .venv/Scripts/python scripts/verify_alljoined.py [--workers 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.download import ALLJOINED_REPO, ALLJOINED_REVISION, fetch, keep_awake, log  # noqa: E402

API = f"https://huggingface.co/api/datasets/{ALLJOINED_REPO}/tree/{ALLJOINED_REVISION}/{{path}}"
RESOLVE = f"https://huggingface.co/datasets/{ALLJOINED_REPO}/resolve/{ALLJOINED_REVISION}/{{path}}"


def remote_files() -> list[dict]:
    """[{path, size, sha256 | None, git_sha1}] for preprocessed_eeg/** and stimuli.zip."""
    out = []
    # the repo root holds the large raw folders: list it non-recursively (one page)
    for p in ("preprocessed_eeg?recursive=true", ""):
        with urllib.request.urlopen(API.format(path=p), timeout=60) as r:
            for f in json.load(r):
                if f["type"] != "file":
                    continue
                if p == "" and f["path"] != "stimuli.zip":
                    continue
                out.append({"path": f["path"], "size": f["size"],
                            "sha256": (f.get("lfs") or {}).get("oid"), "git_sha1": f["oid"]})
    return out


def local_ok(path: Path, f: dict) -> bool:
    if not path.exists() or path.stat().st_size != f["size"]:
        return False
    if f["sha256"]:
        h = hashlib.sha256()
    else:                                            # small non-LFS file: git blob hash
        h = hashlib.sha1(b"blob %d\0" % f["size"])
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 23):
            h.update(chunk)
    return h.hexdigest() == (f["sha256"] or f["git_sha1"])


def check(f: dict, out: Path) -> tuple[str, str]:
    path = out / f["path"]
    if local_ok(path, f):
        return f["path"], "ok"
    log(f"bad or missing: {f['path']} -> re-downloading")
    path.unlink(missing_ok=True)
    fetch(RESOLVE.format(path=f["path"]), path, f["size"])
    return f["path"], "refetched" if local_ok(path, f) else "FAILED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    keep_awake()
    out = ROOT / a.root / "alljoined"
    files = remote_files()
    n_sub = len({f["path"].split("/")[1] for f in files if f["path"].startswith("preprocessed_eeg/sub-")})
    log(f"{len(files)} remote files, {n_sub} subjects")
    with ThreadPoolExecutor(a.workers) as ex:
        status = dict(ex.map(lambda f: check(f, out), files))
    bad = [p for p, s in status.items() if s == "FAILED"]
    (ROOT / "logs" / "verify_alljoined.json").write_text(json.dumps(
        {"n_files": len(files), "n_subjects": n_sub, "failed": bad,
         "refetched": [p for p, s in status.items() if s == "refetched"]}, indent=1))
    log(f"verified {len(files)} files: {len(bad)} failed, "
        f"{sum(s == 'refetched' for s in status.values())} re-downloaded")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
