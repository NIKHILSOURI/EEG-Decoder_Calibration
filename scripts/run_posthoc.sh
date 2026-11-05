#!/bin/sh
# Post hoc additions to the benchmark, one person at a time (see results/bench/ANALYSIS_PLAN.md). Resumable.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-.venv/Scripts/python}
$PY -m src.bench_posthoc --dataset things_eeg2
$PY -m src.bench_posthoc --dataset alljoined
echo ALL_DONE
