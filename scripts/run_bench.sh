#!/bin/sh
# Full calibration benchmark, one fold at a time on the GPU. Resumable: finished folds are skipped.
# Order: the runs the paper needs most come first, so a stop part-way still leaves usable results.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-.venv/Scripts/python}
$PY -m src.run bench --dataset things_eeg2 --seeds 0
$PY -m src.run bench --dataset alljoined --seeds 0
$PY -m src.run bench --dataset things_eeg2 --seeds 1 2
echo ALL_DONE
