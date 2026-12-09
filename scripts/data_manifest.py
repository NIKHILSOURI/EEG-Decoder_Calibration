"""Record which version of each dataset the stored results came from, so a fresh download can be checked.

Writes results/data_manifest.json with, for every raw file the benchmark reads: path, size and SHA-256.
For Alljoined-1.6M it also records the Hugging Face commit that the hub client saved at download time.
Derived caches (data/cache) are not listed: they are rebuilt from these files.

Usage: PYTHONPATH=. python scripts/data_manifest.py            write the manifest
       PYTHONPATH=. python scripts/data_manifest.py --check    compare data/raw with it after a re-download
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "data_manifest.json"
PATTERNS = ["things_eeg2/sub-*/*", "images/things_eeg2/*.zip", "images/things_eeg2/*.npy",
            "alljoined/preprocessed_eeg/**/*", "alljoined/stimuli.zip"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def files() -> list[Path]:
    out = set()
    for pat in PATTERNS:
        out.update(p for p in RAW.glob(pat) if p.is_file())
    return sorted(out)


def alljoined_commit() -> str | None:
    meta = sorted((RAW / "alljoined" / ".cache" / "huggingface" / "download").rglob("*.metadata"))
    commits = {m.read_text().splitlines()[0].strip() for m in meta}
    return commits.pop() if len(commits) == 1 else (sorted(commits) if commits else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fs = files()
    with ThreadPoolExecutor(4) as ex:
        digests = list(ex.map(sha256, fs))
    now = {p.relative_to(RAW).as_posix(): {"bytes": p.stat().st_size, "sha256": d} for p, d in zip(fs, digests)}
    if a.check:
        want = json.loads(OUT.read_text())["files"]
        missing = sorted(set(want) - set(now))
        changed = sorted(k for k in want if k in now and now[k]["sha256"] != want[k]["sha256"])
        print(f"{len(want)} files in manifest: {len(missing)} missing, {len(changed)} different")
        for k in missing[:20] + changed[:20]:
            print("  ", k)
        sys.exit(1 if missing or changed else 0)
    doc = {"sources": {"things_eeg2_eeg": "OSF node anp5v (preprocessed EEG, 63 channels)",
                       "things_eeg2_images": "OSF node y63gw (image set)",
                       "alljoined": "Hugging Face dataset Alljoined/Alljoined-1.6M (preprocessed_eeg/, stimuli.zip)"},
           "alljoined_commit": alljoined_commit(),
           "n_files": len(now), "total_gb": round(sum(v["bytes"] for v in now.values()) / 1e9, 2), "files": now}
    OUT.write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(now)} files, {doc['total_gb']} GB, Alljoined commit {doc['alljoined_commit']}")


if __name__ == "__main__":
    main()
