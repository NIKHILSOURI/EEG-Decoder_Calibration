"""One-person check of the from-scratch reference, run before the post hoc runs on everyone.

The first long run moved sub-01 from 46.0/20.35 to 76.5/30.63 (averaged/realistic, all images), so two questions
decide how the reference can be described: has 6200 steps converged, and do the smaller k also move?
Usage: PYTHONPATH=. python scripts/exploration/check_scratch_steps.py
"""
from src.bench import BenchFold
from src.utils import ROOT, log, save_json


def main() -> None:
    f = BenchFold("things_eeg2", 1, 0, ROOT / "results" / "bench")
    f.setup()
    T = f.target(f.bc["target"])
    out = {}
    for steps, ks in ((6200, [1000, 2000]), (12400, [5000, "all"])):
        f.bc["scratch_steps"] = steps
        out[str(steps)] = f.scratch(T, "new", ks)
        for x in out[str(steps)]:
            log(f"steps={steps} k={x['k']} avg {100 * x['scores']['avg']['cos']['top1']:.1f} rep {100 * x['scores']['rep']['cos']['top1']:.2f} ({x['seconds']:.0f} s)")
        save_json(out, ROOT / "results" / "bench" / "posthoc_checks" / "things_eeg2_sub-01_steps.json")


if __name__ == "__main__":
    main()
