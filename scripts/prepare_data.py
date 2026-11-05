"""Unattended data preparation: finish both downloads (resumable), then convert each
dataset to the unified cache as soon as its download is complete, then verify.
Keeps the PC from idle-sleeping while it runs. Progress: logs/prepare_*.log,
final status: logs/prepare_status.json.

Usage: .venv/Scripts/python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
sys.path.insert(0, str(ROOT))

from src.data.download import keep_awake  # noqa: E402


def run(args: list[str], log: Path, retries: int = 5) -> bool:
    for attempt in range(retries):
        with open(log, "a") as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] $ {' '.join(args)} (attempt {attempt + 1})\n")
            f.flush()
            rc = subprocess.call([PY, "-u", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if rc == 0:
            return True
        time.sleep(60)
    return False


def verify(dataset: str) -> dict:
    from src.data.unified import is_converted, load_subject
    from src.utils import load_config
    cfg = load_config(f"configs/{dataset}.yaml")["dataset"]
    out = {}
    for s in cfg["subjects"]:
        if not is_converted(cfg["cache_dir"], s):
            out[s] = "missing"
            continue
        sd = load_subject(cfg["cache_dir"], s)
        out[s] = {"train": list(sd.train_eeg.shape), "test": list(sd.test_eeg.shape),
                  "test_trials": list(sd.test_trials_eeg.shape) if sd.test_trials_eeg is not None else None,
                  "n_train_images": int(len(set(sd.train_img.tolist()))), "channels": len(sd.ch_names)}
    return out


def pipeline(name: str, download: str, convert: str, status: dict) -> None:
    log = ROOT / "logs" / f"prepare_{name}.log"
    ok = run(["-m", "src.data.download", "--what", download], log)
    if name == "alljoined":                      # checksum every file; re-fetch stalled ones
        ok = run(["scripts/verify_alljoined.py"], log, retries=2)
    status[name] = {"download": ok}
    if ok:
        status[name]["convert"] = run(["-m", convert], log, retries=2)
        status[name]["verify"] = verify(name)
    status[name]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (ROOT / "logs" / "prepare_status.json").write_text(json.dumps(status, indent=1))


def main() -> None:
    keep_awake()
    status: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    jobs = [threading.Thread(target=pipeline, args=("things_eeg2", "things", "src.data.things_eeg2", status)),
            threading.Thread(target=pipeline, args=("alljoined", "alljoined", "src.data.alljoined", status))]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    status["all_done"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (ROOT / "logs" / "prepare_status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
