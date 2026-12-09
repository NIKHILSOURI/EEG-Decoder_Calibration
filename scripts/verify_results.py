"""Check a copy of this repository against its stored results. Needs no GPU and no EEG data.

  1. Every stored result JSON still matches results/bench/SHA256SUMS.
  2. Every number copied by hand into results/paper/RESULTS.md matches the generated tables.

Run `python -m src.run bench_report` first to regenerate the tables. Exits non-zero on any mismatch.
Usage: PYTHONPATH=. python scripts/verify_results.py
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "paper" / "tables"
SUMS = ROOT / "results" / "bench" / "SHA256SUMS"
bad = 0


def fail(*msg) -> None:
    global bad
    bad += 1
    print("MISMATCH", *msg)


def check(label: str, value: float, want: float, nd: int = 2) -> None:
    # one unit in the last place: the text rounds half up, pandas rounds half to even
    if abs(float(value) - want) > 1.01 * 10 ** -nd:
        fail(label, "table", round(float(value), nd + 2), "text", want)


def check_sums() -> int:
    n = 0
    for line in SUMS.read_text().splitlines():
        digest, name = line.split("  ", 1)
        n += 1
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            fail("sha256", name)
    return n


def means(ds, method, k, target="new", scoring="cos"):
    c = pd.read_csv(T / f"curve_{ds}.csv")
    c = c[(c.metric == "top1") & (c.target == target) & (c.scoring == scoring) & (c.method == method) & (c.k == k)]
    return c.set_index("protocol")["mean"]


def check_budget_tables(doc: str) -> None:
    for ds, head in {"things_eeg2": "## Table 1.", "alljoined": "## Table 2."}.items():
        block = doc[doc.index(head):]
        block = block[:block.index("**Reported budget")]
        c = pd.read_csv(T / f"curve_{ds}.csv")
        c = c[(c.metric == "top1") & (c.target == "new") & (c.scoring == "cos")]
        t = pd.read_csv(T / f"tests_{ds}.csv")
        t = t[t.family == "2_budget"]
        for line in block.splitlines():
            m = re.match(r"\| (\d+) \|", line)
            if not m:
                continue
            k = int(m.group(1))
            cells = [x.strip() for x in line.strip("|").split("|")]
            method = "finetune" if k else "zero_shot"
            for proto, cell in (("rep", cells[2]), ("avg", cells[6])):
                g = c[(c.method == method) & (c.k == k) & (c.protocol == proto)].iloc[0]
                a, lo, hi = map(float, re.findall(r"-?\d+\.\d+", cell))
                check(f"{ds} k={k} {proto} mean", g["mean"], a)
                check(f"{ds} k={k} {proto} lo", g.ci_lo, lo)
                check(f"{ds} k={k} {proto} hi", g.ci_hi, hi)
            if k:
                r = t[(t.k == k) & (t.protocol == "rep")].iloc[0]
                v = t[(t.k == k) & (t.protocol == "avg")].iloc[0]
                check(f"{ds} k={k} rep gain", r["diff"], float(cells[3]))
                check(f"{ds} k={k} avg gain", v["diff"], float(cells[7]))
                if (r.better, r.worse) != tuple(map(int, cells[4].split("/"))):
                    fail("people", ds, k, r.better, r.worse, cells[4])
                check(f"{ds} k={k} rep holm", r.p_holm, float(cells[5]), 4 if float(cells[5]) < 0.001 else 3)
                check(f"{ds} k={k} avg holm", v.p_holm, float(cells[8]), 3)


def check_other_tables() -> None:
    # Table 5, scoring
    want = {"cos": (11.73, 28.12, 2.56, 7.58), "bank": (13.14, 35.58, 2.53, 9.18), "bank_500": (13.17, 35.13, 2.59, 9.24), "csls": (13.02, 39.20, 2.54, 10.21),
            "csls_centered": (12.27, 35.17, 2.13, 7.18), "procrustes_mnn": (9.86, 30.58, 1.81, 6.05)}
    for sc, w in want.items():
        a, b = means("things_eeg2", "zero_shot", 0, scoring=sc), means("alljoined", "zero_shot", 0, scoring=sc)
        for v, x in zip((a.rep, a.avg, b.rep, b.avg), w):
            check(f"scoring {sc}", v, x)
    # Table 3, old target
    for ds, w in {"things_eeg2": (6.38, 12.95, 10.82, 24.75), "alljoined": (1.94, 4.66, 2.72, 7.00)}.items():
        z, f = means(ds, "zero_shot", 0, "old"), means(ds, "finetune", 5000, "old")
        for v, x in zip((z.rep, z.avg, f.rep, f.avg), w):
            check(f"old target {ds}", v, x)
    # Table 4, from scratch
    scratch = {"things_eeg2": {("scratch", 1000): (6.63, 25.35), ("scratch", 2000): (10.89, 34.90), ("scratch", 5000): (18.11, 43.75), ("scratch", 16540): (22.43, 47.65),
                               ("scratch_long", 5000): (17.62, 56.05), ("scratch_long", 16540): (32.52, 70.30)},
               "alljoined": {("scratch", 1000): (1.39, 5.42), ("scratch", 2000): (1.94, 7.63), ("scratch", 5000): (3.21, 10.26), ("scratch", 16540): (4.77, 14.34),
                             ("scratch_long", 5000): (2.13, 9.13), ("scratch_long", 16540): (4.27, 16.63)}}
    for ds, w in scratch.items():
        for (m, k), x in w.items():
            s = means(ds, m, k)
            check(f"{ds} {m} {k} rep", s.rep, x[0])
            check(f"{ds} {m} {k} avg", s.avg, x[1])
    # post hoc tests of fine-tune at k=5000
    rows = {"things_eeg2": [("rep", 5000, "long", 6.20, 10, 0, .012), ("avg", 5000, "long", .55, 6, 4, .846), ("rep", 16540, "long", -8.69, 0, 10, .012),
                            ("avg", 16540, "long", -13.70, 0, 10, .012), ("rep", 16540, "planned", 1.40, 9, 1, .012), ("avg", 16540, "planned", 8.95, 9, 0, .012)],
            "alljoined": [("avg", 5000, "long", 5.53, 17, 2, .001), ("rep", 16540, "long", -.07, 12, 7, 1.0), ("avg", 16540, "long", -1.97, 5, 12, .093),
                          ("rep", 16540, "planned", -.58, 2, 17, .002), ("avg", 16540, "planned", .32, 10, 7, 1.0)]}
    for ds, rs in rows.items():
        t = pd.read_csv(T / f"tests_posthoc_{ds}.csv")
        t = t[t.family == "P1_long_scratch"]
        for proto, k, kind, d, b, w, p in rs:
            r = t[(t.protocol == proto) & (t.k == k) & t.label.str.contains(kind)].iloc[0]
            check(f"post hoc {ds} {proto} {k} {kind} diff", r["diff"], d)
            check(f"post hoc {ds} {proto} {k} {kind} p", r.p_holm, p, 3)
            if (r.better, r.worse) != (b, w):
                fail("post hoc people", ds, proto, k, kind, r.better, r.worse)
    # sensitivity to earlier looks at the data
    s = pd.read_csv(T / "tests_things_eeg2_without_looked_at.csv")
    s = s[s.protocol == "rep"]
    for fam, k, d in (("1_target", 0, 5.39), ("2_budget", 200, 1.51), ("2_budget", 500, 3.20), ("2_budget", 1000, 5.57), ("2_budget", 5000, 12.23)):
        check(f"without 1 and 10, k={k}", s[(s.family == fam) & (s.k == k)]["diff"].iloc[0], d)
    s = pd.read_csv(T / "tests_things_eeg2_untouched.csv")
    s = s[s.protocol == "rep"]
    for fam, k, d in (("1_target", 0, 6.34), ("2_budget", 200, 1.82), ("2_budget", 5000, 13.20)):
        check(f"subs 6-9, k={k}", s[(s.family == fam) & (s.k == k)]["diff"].iloc[0], d)
    # hindsight ridge bound
    for ds, w in {"things_eeg2": {1000: (12.22, 29.13), 5000: (12.92, 30.18), 16540: (13.71, 30.80)}, "alljoined": {1000: (2.86, 8.82), 5000: (3.11, 9.05), 16540: (3.32, 9.66)}}.items():
        o = pd.read_csv(T / f"oracle_{ds}.csv").groupby("k")[["rep", "avg"]].mean() * 100
        for k, x in w.items():
            check(f"hindsight ridge {ds} {k}", o.loc[k, "rep"], x[0])
            check(f"hindsight ridge {ds} {k}", o.loc[k, "avg"], x[1])
    # blanked windows
    for ds, w in {"things_eeg2": (2.93, 8.56, 8.02, 4.60, 3.15, 1.17), "alljoined": (.11, 1.12, .86, .86, .63, .16)}.items():
        x = pd.read_csv(T / f"windows_{ds}.csv")
        x = x[(x.model == "new") & (x.protocol == "rep")].groupby("window").lost.mean() * 100
        for n, v in zip(("0-100", "100-200", "200-300", "300-400", "400-600", "600-800"), w):
            check(f"window {ds} {n}", x[n], v)
    # similarity-structure match, old / new / fine-tuned
    rsa = {"things_eeg2": {"pixels": (.052, .056, .073), "L4": (.294, .298, .303), "L8": (.317, .319, .327), "L12": (.320, .320, .341), "L16": (.299, .293, .326),
                           "L24": (.208, .203, .229), "L32": (.174, .170, .197), "final": (.175, .172, .203)},
           "alljoined": {"pixels": (.013, .017, .018), "L4": (.183, .176, .189), "L8": (.198, .194, .207), "L12": (.202, .204, .217), "L16": (.188, .195, .205),
                         "L24": (.128, .136, .142), "L32": (.111, .119, .123), "final": (.113, .122, .125)}}
    for ds, rows_ in rsa.items():
        r = pd.read_csv(T / f"reading_{ds}.csv")
        r = r[r.kind == "rsa"].groupby(["model", "space"]).value.mean()
        for sp, x in rows_.items():
            for m, v in zip(("old", "new", "new_adapted"), x):
                check(f"similarity {ds} {sp} {m}", r[(m, sp)], v, 3)


def main() -> None:
    n = check_sums()
    check_budget_tables((ROOT / "results" / "paper" / "RESULTS.md").read_text(encoding="utf8"))
    check_other_tables()
    print(f"checked {n} result files and the tables in RESULTS.md: {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
