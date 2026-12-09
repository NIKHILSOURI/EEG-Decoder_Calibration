# What a new brain costs: calibrating EEG image decoders

A benchmark of how much recording a new person needs for EEG image retrieval.

Code, stored results and analysis for *What a New Brain Costs: Calibrating EEG Image Decoders* (Neuro for AI & AI for Neuro workshop, AAAI-27).

A decoder trained on other people is calibrated to a new person with k of their labelled images, and tested on 200-way image retrieval on images it has never seen. We measure accuracy against recording time on THINGS-EEG2 (10 people, 63 channels) and Alljoined-1.6M (19 usable people, 32 channels).

All results, limits and what they do and do not support are in [`results/paper/RESULTS.md`](results/paper/RESULTS.md). The plan written before the runs, with every later addition labelled, is [`results/bench/ANALYSIS_PLAN.md`](results/bench/ANALYSIS_PLAN.md).

## Reproducing the results

There are three levels. The first two need no EEG data and no GPU.

**Setup** (Python 3.11):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt   # Linux: .venv/bin/python
```

The lock file pins the CUDA 12.1 build of PyTorch. On a machine without it, install PyTorch 2.5.1 for your platform first and use `requirements.txt`.

**Level 1: rebuild every table and figure from the stored results** (about 1 minute).

```bash
PYTHONPATH=. .venv/Scripts/python -m src.run bench_report
PYTHONPATH=. .venv/Scripts/python scripts/verify_results.py
```

The first command writes `results/paper/tables/`, `results/paper/figures/` and `numbers.json` from the 49 runs and 106 post hoc files in `results/bench/`. The second checks those files against `results/bench/SHA256SUMS` and the numbers in `RESULTS.md` against the tables.

**Level 2: run the tests on synthetic data** (about 20 minutes on a CPU).

```bash
PYTHONPATH=. .venv/Scripts/python -m pytest tests -q
```

**Level 3: rerun everything from the raw data** (about 118 GB of data, about 24 hours on the GPU below).

```bash
# 1. Download (resumable), then verify Alljoined
python -m src.data.download --what things
python -m src.data.download --what alljoined
python scripts/verify_alljoined.py
# 2. Convert to one per-person format (CPU)
python -m src.data.things_eeg2
python -m src.data.alljoined
# 3. Image targets: final CLIP output and intermediate layers (GPU)
python -m src.features.clip_extract --dataset things_eeg2
python -m src.features.clip_extract --dataset alljoined
python -m src.features.clip_layers --dataset things_eeg2
# 4. The benchmark, then the post hoc additions (GPU, resumable)
sh scripts/run_bench.sh
sh scripts/run_posthoc.sh
PYTHONPATH=. python -m src.bench_posthoc --dataset things_eeg2 --one_rep   # and --dataset alljoined
PYTHONPATH=. python -m src.bench_sessions --dataset things_eeg2             # and --dataset alljoined
PYTHONPATH=. python -m src.bench_neighbours                                 # Alljoined-1.6M, no training
PYTHONPATH=. python scripts/exploration/check_scratch_steps.py
# 5. Statistics, tables and figures
python -m src.run bench_report
```

Every Python command runs from the repository root with `PYTHONPATH=.` and the environment above. On Linux, call the shell scripts as `PY=.venv/bin/python sh scripts/run_bench.sh`.

### Time measured on our machine

| Stage | Time |
|---|---|
| THINGS-EEG2, seed 0, 10 people, with controls and comparisons | 6.3 h |
| Alljoined-1.6M, seed 0, 19 people, with controls and comparisons | 8.9 h |
| THINGS-EEG2, seeds 1 and 2, 20 runs | 4.6 h |
| Post hoc additions, 29 people | 4.0 h |

### Environment

AMD Ryzen 7 6800H, 32 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB, driver 591.86), Windows 11 Pro, Python 3.11.9, PyTorch 2.5.1 with CUDA 12.1. Package versions are in `requirements-lock.txt`.

### Randomness

Seeds 0, 1 and 2 set the Python, NumPy and PyTorch generators through `src/utils.py: seed_everything`. Context images for a person are `np.sort(default_rng(1000 * seed + draw).permutation(n)[:k])`, so contexts are nested over k. We did not force deterministic GPU operations, so a rerun may differ slightly from the stored results, especially on other hardware. A retrained encoder for THINGS-EEG2 sub-01 reproduced its scores (22.0 averaged, 10.70 four-repetition).

### What is not in this repository

- **EEG data and images.** They are not ours to redistribute. The commands above fetch them from their sources, under the licenses given below.
- **Trained encoders** (`*.pt`, about 350 MB). They are retrained by Level 3. Level 1 does not need them.

### Where each result comes from

| Result | Code | Output |
|---|---|---|
| Fixed settings | `configs/bench.yaml`, `configs/model.yaml` | |
| Target | `src/features/targets.py`, `src/features/clip_layers.py` | |
| One benchmark run | `src/bench.py` | `results/bench/{dataset}/` |
| Post hoc additions | `src/bench_posthoc.py`, `scripts/exploration/check_scratch_steps.py` | `results/bench/posthoc/`, `results/bench/posthoc_checks/` |
| Statistics and tables | `src/stats/bench.py` | `results/paper/tables/` |
| Figures | `src/viz/bench_figures.py` | `results/paper/figures/` |
| Choice of target and settings (exploratory, before the settings were frozen) | `scripts/exploration/` | `results/explore/`, `results/explore/EXPLORATION_NOTES.md` |

## Data

* **THINGS-EEG2**: OSF `anp5v`, the 63-channel preprocessed release (100 Hz, MVNN-whitened),
  so full-scalp electrode maps are possible; the standard 17 posterior channels are a
  subset (`channels: posterior17`). Images: OSF `y63gw`. The release keeps a 64th `stim`
  (trigger) row in the channel axis; the converters drop it (`unified.eeg_channel_index`).
* **Alljoined-1.6M**: Hugging Face, `preprocessed_eeg/` + `stimuli.zip` only (CC-BY-NC-SA:
  non-commercial use). 250 Hz -> resampled to 100 Hz (edge-aware padding). Uses the same
  16,540 + 200 THINGS images as THINGS-EEG2. **sub-08 is excluded**: in the released files it
  is not whitened (values ~1e-5 vs ~1) and has 301 time stamps for 250 samples, so its
  timing cannot be recovered; 19 subjects remain, and the benchmark holds out all 19.
* Both datasets ship pickled arrays; they are loaded with a restricted unpickler that can
  only rebuild numpy/builtin objects (`src/utils.py: safe_load_pickled`).
* Unified window: 0-800 ms at 100 Hz (T = 80).

## Protocol and leakage rules

* Leave-one-subject-out. The held-out person contributes nothing to training (encoders,
  channel normalisation, ICL). Its context comes from its training-image trials, its
  queries from the 200 test images (concepts never used anywhere in training).
* All methods share one encoder per fold and see identical context rows for a given
  (subject, k, seed); contexts are nested over k and saved in `results/*/contexts/`.
* Two query protocols, both always reported:
  * `rep` (primary): each query averages as many repetitions as a training image (4), the
    same signal-to-noise as one calibration image (the "four-repetition test");
  * `avg`: each test image averaged over all ~80 repetitions (standard benchmark).

## The older in-context pipeline (not the source of the benchmark results)

The project began with a decoder that adapts to a new person by reading their labelled trials, with no gradient updates. It gained nothing over no calibration on the one person it was run on, with the old target. Its code remains here because that failure is reported. The commands are `python -m src.run within|fold|all|aggregate`, and its stored runs are in `results/things_eeg2/`.

### Layout

| Path | What |
|---|---|
| `configs/` | dataset configs and all hyper-parameters (`model.yaml`) |
| `src/data/` | download, converters to the unified format, synthetic subjects, episode sampler |
| `src/features/clip_extract.py` | CLIP image embeddings |
| `src/models/` | NICE-style EEG encoder, in-context decoder, adapter |
| `src/baselines/` | zero-shot, CSLS / centering / Procrustes-MNN (label-free), kNN, ridge, fine-tune, adapter |
| `src/train/` | contrastive encoder training, ICL meta-training |
| `src/eval/` | retrieval, forgetting, controls, brain maps, attention |
| `src/pipeline.py` | one LOSO fold end to end -> `results/{dataset}/{dataset}_sub-XX_seedY.json` |
| `src/stats/tests.py` | Wilcoxon + Holm, rank-biserial r, bootstrap CIs |
| `src/viz/figures.py` | figures for the in-context pipeline |
| `tests/` | unit tests, converter tests on fake raw files, end-to-end fold on fake data |

### Design decisions found during testing

1. **Subject cross-fitting.** If the encoder has seen the people that ICL episodes are
   built from, their embeddings carry no person-specific error, and the decoder learns to
   ignore the context. Each fold therefore trains 3 extra encoders, each without one group
   of training subjects; episodes from group j use the encoder that never saw group j.
   Ablation: `icl_insample` (episodes embedded by the all-subject encoder).
2. **Task diversity / memorisation.** With ~10 real people a transformer memorises their
   mappings instead of learning to infer a new one (validation on known people improves,
   new people get worse). Remedies: many synthetic subjects (10 per real one), a validation
   person excluded from meta-training, and step-0 checkpointing (never worse than the
   starting point on validation).
3. **Ridge readout.** A plain transformer did not learn in-context calibration within the
   budget (it stayed at zero-shot while closed-form ridge gained a lot). The decoder
   therefore receives the closed-form ridge solution from the same context and learns a
   residual refinement (zero-initialised: starts exactly at ridge). Still no gradient
   updates at test time. Ablation: `icl_pure`.
4. **Alpha selection by LOO retrieval margin**, not squared error: squared error rewards
   pulling every prediction toward the mean CLIP vector, which hurts retrieval.
5. **Concept split.** Encoders train on 70 % of training concepts (A); ICL episodes use the
   other 30 % (B), so episode embeddings are out-of-sample in images as well.

### Experiments (per fold JSON keys)

| Key | Content |
|---|---|
| `main`, `label_free` | primary protocol: top-1/top-5/mean rank for every method and k |
| `secondary.avg` | the same for the 80-repetition protocol (with per-query ranks) |
| `forgetting` | old-subject accuracy before/after fine-tune and adapter (ICL: unchanged) |
| `controls` | shuffled context, noise query, wrong-subject context, permutation test |
| `brainmaps` | accuracy per time window, per electrode group, per single electrode |
| `attention` | does the query attend to semantically related context images? |
| `train`, `timings` | encoder / ICL training curves, run times |

Ablation variants (`icl_synth0`, `icl_synth3`, `icl_insample`, `icl_pure`) are trained for
seed 0 only (`--ablation_seeds`); everything else runs for seeds 0, 1, 2.
