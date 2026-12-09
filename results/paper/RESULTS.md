# Results for the paper: how much recording does a new person need?

Compiled 2026-11-04. Every number here comes from `results/bench/`, through the tables in `results/paper/tables/`. Nothing below is draft paper text. The plan written before the runs, with every later addition labelled, is `results/bench/ANALYSIS_PLAN.md`.

## Bottom line

With a better image target and fine-tuning, a decoder trained on other people improves steadily as a new person gives more labelled data. How much data it takes depends strongly on the dataset: 200 images (2.7 min of stimulus) on THINGS-EEG2, 2000 images (27 min) on Alljoined-1.6M, on the four-repetition test.

With limited recording this beats training from nothing on the same images on the four-repetition test, on both datasets. It does not replace a full recording on THINGS-EEG2, where a person's own 16,540 images win for all 10 people.

The in-context decoder that the project started with did not work and is not a result of this benchmark.

## What can and cannot be claimed

| Claim | Status | Evidence |
|---|---|---|
| New target beats old target with no calibration | Supported on both datasets | Four-repetition: THINGS 6.38 to 11.82, 10 of 10; Alljoined 1.94 to 2.56, 17 of 19 |
| Fine-tuning gains from a measurable budget | Supported, budget differs by dataset | THINGS 200 images, Alljoined 2000 images (four-repetition) |
| Fine-tuning beats from-scratch on the same images, up to 2000 images | Supported as run on everyone with 1240 steps. Longer training checked on sub-01 only | THINGS four-repetition 20.15 vs 10.89 at 2000; Alljoined 3.37 vs 1.94 |
| Fine-tuning beats from-scratch at 5000 images | Four-repetition test only, on THINGS. Both tests on Alljoined | THINGS four-repetition 23.82 vs 17.62; averaged 56.60 vs 56.05, no difference |
| Calibration replaces a full recording | **Not supported on THINGS.** Mixed on Alljoined | THINGS 23.82 vs 32.52, 0 of 10 people favour calibration |
| Correcting only the final embedding helps | **Not supported** | Ridge is below no calibration at every size tested |
| The gain is specific to the person | Supported | Another person's data and shuffled labels both score far below true calibration |
| The decoder reads pixels | Not supported | Similarity match to pixels 0.056, to layer 12 0.320 (THINGS) |
| In-context decoding works | **Failed earlier**, one person, old target | Not rerun. Supported across people only indirectly, by the small hindsight ridge bound |

## What ran

- **THINGS-EEG2:** 10 people, each held out in turn, 3 seeds, 63 channels. 30 runs.
- **Alljoined-1.6M:** 19 usable people, each held out in turn, 1 seed, 32 channels. Sub-08 excluded: its released file is not whitened and has 301 time stamps for 250 samples.
- **Encoder:** NICE-style TSConv, InfoNCE, 40 epochs, 100 Hz, 0-800 ms.
- **New target:** ViT-H-14 layer 12 and layer 16 patch means, centred on training images, normalised, concatenated (2560-d). **Old target:** final CLIP output (1024-d).
- **Calibration:** whole-encoder fine-tune, 100 steps, learning rate 1e-4, stopping on a 20% split of the person's own context.
- **Tests:** 200-way top-1, plain cosine. *Four-repetition* is 4 repetitions per query, about 4000 queries. *Averaged* is about 80 repetitions per query, 200 queries, the usual benchmark. Chance is 0.5%.
- **Stimulus time:** k images x 4 repetitions x 200 ms. It excludes setup and breaks.
- **Statistics:** one person is one unit. Seeds and context draws are averaged within a person first. Two-sided Wilcoxon signed-rank, Holm within each family and dataset, pooled across both test protocols. 95% CIs bootstrap over people.
- **Stability:** on THINGS, four-repetition top-1 by seed was 11.82, 11.55, 11.81 with no calibration and 23.82, 23.66, 24.07 at k=5000.

## Table 1. Calibration budget, THINGS-EEG2 (10 people, 3 seeds)

Gain is against no calibration, in points. Better/worse counts people on the four-repetition test. With 10 people and 16 tests the smallest possible Holm p is 0.031, so 0.031 is the floor and not a weak result.

| k | Stimulus | Four-repetition top-1 [95% CI] | Gain | Better/worse | Holm p | Averaged top-1 [95% CI] | Gain | Holm p |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 11.73 [10.29, 13.26] | | | | 28.12 [25.08, 31.43] | | |
| 25 | 20 s | 11.58 [10.26, 13.05] | -0.15 | 4/6 | 0.645 | 28.07 [25.21, 30.88] | -0.04 | 0.770 |
| 50 | 40 s | 12.01 [10.68, 13.44] | +0.28 | 7/3 | 0.252 | 29.73 [27.50, 32.07] | +1.61 | 0.109 |
| 100 | 1.3 min | 12.34 [11.02, 13.78] | +0.62 | 9/1 | 0.068 | 31.32 [29.11, 33.76] | +3.20 | 0.035 |
| 200 | 2.7 min | 13.13 [11.72, 14.63] | +1.40 | 9/1 | 0.031 | 34.93 [33.20, 36.94] | +6.82 | 0.031 |
| 500 | 6.7 min | 14.83 [13.25, 16.51] | +3.11 | 10/0 | 0.031 | 39.76 [37.89, 42.00] | +11.64 | 0.031 |
| 1000 | 13 min | 17.17 [15.37, 19.03] | +5.44 | 10/0 | 0.031 | 45.41 [43.59, 47.49] | +17.29 | 0.031 |
| 2000 | 27 min | 20.20 [18.18, 22.28] | +8.47 | 10/0 | 0.031 | 50.63 [48.78, 52.63] | +22.52 | 0.031 |
| 5000 | 67 min | 23.85 [21.61, 26.19] | +12.13 | 10/0 | 0.031 | 56.18 [54.20, 58.27] | +28.07 | 0.031 |

**Reported budget:** 200 images on the four-repetition test, 100 on the averaged test.

## Table 2. Calibration budget, Alljoined-1.6M (19 people, 1 seed)

| k | Stimulus | Four-repetition top-1 [95% CI] | Gain | Better/worse | Holm p | Averaged top-1 [95% CI] | Gain | Holm p |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 2.56 [2.11, 3.02] | | | | 7.58 [6.26, 8.79] | | |
| 25 | 20 s | 2.47 [2.04, 2.92] | -0.09 | 6/12 | 0.386 | 7.54 [6.26, 8.71] | -0.04 | 1.000 |
| 50 | 40 s | 2.43 [2.00, 2.89] | -0.12 | 5/13 | 0.386 | 7.08 [5.93, 8.20] | -0.50 | 1.000 |
| 100 | 1.3 min | 2.49 [2.04, 2.96] | -0.07 | 5/14 | 0.637 | 7.63 [6.33, 8.85] | +0.05 | 1.000 |
| 200 | 2.7 min | 2.46 [2.03, 2.91] | -0.09 | 10/9 | 1.000 | 7.62 [6.30, 8.94] | +0.04 | 1.000 |
| 500 | 6.7 min | 2.62 [2.12, 3.15] | +0.06 | 11/8 | 1.000 | 8.58 [7.11, 10.03] | +1.00 | 0.363 |
| 1000 | 13 min | 2.93 [2.35, 3.57] | +0.37 | 14/5 | 0.091 | 10.05 [8.13, 11.96] | +2.47 | 0.039 |
| 2000 | 27 min | 3.37 [2.67, 4.13] | +0.82 | 15/3 | 0.014 | 11.16 [8.71, 13.68] | +3.58 | 0.031 |
| 5000 | 67 min | 4.20 [3.28, 5.18] | +1.64 | 18/1 | 0.0001 | 14.66 [11.84, 17.58] | +7.08 | 0.002 |

**Reported budget:** 2000 images on the four-repetition test, 1000 on the averaged test. The small losses at 25 and 50 images do not survive correction.

The two datasets are described side by side and not tested against each other, because the people, hardware and channel counts all differ. Alljoined is low on an absolute scale. Sub-09 gains nothing even at k=5000 (1.01 to 0.96 four-repetition), and sub-19 stays near chance (0.65 to 1.18).

## Table 3. Target, no calibration (seed 0)

| | THINGS old | THINGS new | Alljoined old | Alljoined new |
|---|---|---|---|---|
| Four-repetition top-1 | 6.38 | 11.82 | 1.94 | 2.56 |
| Averaged top-1 | 12.95 | 27.95 | 4.66 | 7.58 |
| People better, four-repetition | | 10 of 10 | | 17 of 19 |
| People better, averaged | | 10 of 10 | | 16 of 19 |
| Holm p, four-repetition / averaged | | 0.004 / 0.004 | | 0.0001 / 0.0007 |

**Descriptive comparison.** On THINGS the target change alone beats 5000 images of calibration on the old target: 11.82 vs 10.82 four-repetition, 27.95 vs 24.75 averaged. On Alljoined they are similar: 2.56 vs 2.72 four-repetition, 7.58 vs 7.00 averaged.

## Table 4. Fine-tuning vs a person's own data alone (seed 0, same images)

Four-repetition / averaged top-1. "Planned" is 1240 gradient steps. "Long" is 6200 steps and is post hoc.

| Images | Stimulus | THINGS fine-tune | THINGS planned | THINGS long | Alljoined fine-tune | Alljoined planned | Alljoined long |
|---|---|---|---|---|---|---|---|
| 1000 | 13 min | 17.18 / 47.00 | 6.63 / 25.35 | sub-01 only | 2.89 / 10.24 | 1.39 / 5.42 | not run |
| 2000 | 27 min | 20.15 / 51.60 | 10.89 / 34.90 | sub-01 only | 3.37 / 11.16 | 1.94 / 7.63 | not run |
| 5000 | 67 min | 23.82 / 56.60 | 18.11 / 43.75 | 17.62 / 56.05 | 4.20 / 14.66 | 3.21 / 10.26 | 2.13 / 9.13 |
| All 16,540 | 3.7 h | | 22.43 / 47.65 | 32.52 / 70.30 | | 4.77 / 14.34 | 4.27 / 16.63 |

**Planned tests.** Fine-tuning beats planned from-scratch at every k on both datasets and both tests (all Holm p at most 0.012).

**Post hoc tests, fine-tune at k=5000 against:**

| Compared with | THINGS four-repetition | THINGS averaged | Alljoined four-repetition | Alljoined averaged |
|---|---|---|---|---|
| Long, k=5000 | +6.20, 10/0, p=0.012 | +0.55, 6/4, p=0.846 | +2.07, 19/0, p<0.0001 | +5.53, 17/2, p=0.001 |
| Long, all images | -8.69, 0/10, p=0.012 | -13.70, 0/10, p=0.012 | -0.07, 12/7, p=1.000 | -1.97, 5/12, p=0.093 |
| Planned, all images | +1.40, 9/1, p=0.012 | +8.95, 9/0, p=0.012 | -0.58, 2/17, p=0.002 | +0.32, 10/7, p=1.000 |

**How to read this honestly:**
- **The planned comparison understated own-data training on THINGS.** Five times the steps moved all-image training from 22.43 / 47.65 to 32.52 / 70.30. Any statement about the within-person ceiling must use the long runs.
- **Longer training did not help everywhere.** On Alljoined it lowered four-repetition accuracy (k=5000: 3.21 to 2.13, 0 of 19 improved; all images: 4.77 to 4.27), and also the averaged test at k=5000 (10.26 to 9.13, not significant). No single step count is best for own-data training on both datasets, so neither number is a tuned ceiling.
- **Convergence, sub-01 only:** 12,400 steps gave 76.5 / 30.73 on all images against 76.5 / 30.63 at 6200 (averaged/four-repetition), and 58.5 / 14.92 at k=5000 against 60.5 / 16.78.
- **Sizes not rerun:** k=1000 and 2000 were checked with long training on sub-01 only (22.5 / 5.38 and 41.0 / 9.32, averaged/four-repetition), both far below fine-tuning. That rests on one person.
- **Fine-tuning may also be under-trained.** Its best step was the last one in 100% of THINGS runs at k=1000 and above. Its settings were chosen on sub-01, where more steps or a higher learning rate were worse or about equal.

## Table 5. Scoring with no calibration, new target (all seeds)

Transductive rules need every test query at once, so they are kept apart. None of these was used for a claim.

| Scoring | Needs | THINGS four-repetition | THINGS averaged | Alljoined four-repetition | Alljoined averaged |
|---|---|---|---|---|---|
| Cosine | Nothing | 11.73 | 28.12 | 2.56 | 7.58 |
| Bank CSLS | Unlabelled EEG, 16,540 images | 13.14 | 35.58 | 2.53 | 9.18 |
| Bank CSLS, 500 | Unlabelled EEG, 500 images | 13.17 | 35.13 | 2.59 | 9.24 |
| CSLS | All test queries | 13.02 | 39.20 | 2.54 | 10.21 |
| Centred CSLS | All test queries | 12.27 | 35.17 | 2.13 | 7.18 |
| Procrustes-MNN | All test queries | 9.86 | 30.58 | 1.81 | 6.05 |

- A bank of only 500 unlabelled images does as well as the full one (THINGS averaged: 35.13, 36.00, 35.75, 35.58 for 500, 2000, 5000, all).
- On THINGS four-repetition, the bank gain (+1.41) is about what 200 labelled images buy (+1.40). This was not tested.
- The bank gives nothing on Alljoined four-repetition.
- Procrustes-MNN is a simplified relative of SCORE, not a reimplementation.

**Labels against a bank of the same images (post hoc, family P4, `tests_posthoc_{dataset}.csv`).** Fine-tuning minus bank, four-repetition test. THINGS: k=500 +1.70 (8/2, p=0.074), k=2000 +6.96 (10/0, p=0.012), k=5000 +10.65 (10/0, p=0.012). Alljoined: k=500 +0.13 (11/8, p=0.625), k=2000 +0.84 (16/3, p=0.001), k=5000 +1.65 (18/1, p<0.001).

**Who gains (post hoc, unadjusted, `predictors_{dataset}.csv`).** Spearman between accuracy with no calibration and gain at k=5000. Four-repetition: THINGS 0.406 (p=0.244), Alljoined 0.665 (p=0.002). Averaged on THINGS: -0.894 (p<0.001). Gain contains the starting accuracy, so these are partly arithmetic.

**One repetition per query (post hoc, after review; `onerep_{dataset}.csv`, `tests_onerep_{dataset}.csv`, seed 0, draw 0).** Top-1 with no calibration: THINGS 4.71, Alljoined 1.40. Gain over no calibration, Holm within this family: THINGS k=200 +0.18 (6/4, p=0.275), k=1000 +1.34 (10/0, p=0.012), k=5000 +3.72 (10/0, p=0.012); Alljoined k=200 -0.07 (3/16, p=0.038), k=1000 +0.13 (13/6, p=0.116), k=5000 +0.56 (18/1, p<0.0001). The same rerun reproduced every stored seed-0 four-repetition score exactly (116 person-size pairs, largest difference 0.00 points; `numbers.json`).

**Cross-session calibration (post hoc, after the second review; `sessions_{dataset}.csv`, `tests_sessions_{dataset}.csv`, seed 0, draw 0).** Four-repetition queries from test trials of sessions 3-4; fine-tuning on the same k images averaged over their two early-session (1-2) or two late-session (3-4) repetitions. THINGS: no calibration 11.34; k=1000 early 14.68, late 15.73; k=2000 early 17.15, late 18.66. Early-session calibration gained at both sizes (10/10, Holm p=0.012) and kept 76% and 79% of the same-session gain; the late-minus-early gap (1.05 and 1.51) survived correction (9/1 and 10/0, p=0.012). Alljoined: no calibration 2.57; k=5000 early 3.31 (+0.73, 13/6, Holm p=0.099), late 3.58 (+1.01, 15/4, p=0.008); smaller k did not gain. Both datasets were whitened per session by their authors, so the gaps are a lower bound for a fully prospective session. THINGS-EEG2 session labels are reconstructed from the authors' preprocessing code (fixed shuffle seed 20200220); Alljoined labels come from the released metadata.

**Neighbour control (Alljoined, post hoc after the third review; `neighbour_ranks_alljoined.csv`, `tests_neighbour_ranks_alljoined.csv`, seed 0, no calibration).** For each single test trial, the gallery image shown at lag -2, -1, +1 or +2 in the same sequence, if eligible (inside the sequence, a gallery image, not the shown image): 94.5% of trials at lag +-1, 89.5% at +-2. Mean percentile among the non-target gallery images (50 = no preference) against one matched random non-target per trial, Holm over the four lags: lag -1 45.76 vs 50.00 (0/19 above, p<0.001), lag +1 43.62 vs 50.00 (0/19, p<0.001), lag -2 50.14 vs 50.00 (11/19, p=0.374), lag +2 49.34 vs 50.01 (2/19, p<0.001). Target-space cosine between neighbour and shown image 0.012, the same as over all gallery pairs (0.012). The shown image's own percentile is 61.65. The first version of this control (top-1 only, `neighbours_alljoined.csv`: 0.34% and 0.29% against 0.5% chance) used metadata row labels as positions, which shifted a few neighbours for participant 6; it is kept as stored but no longer reported.

**Shape of the curves (post hoc; `efficiency_summary_{dataset}.csv`).** Slope of four-repetition top-1 against log2 k for k >= 200: THINGS +2.37 points per doubling [2.15, 2.60], 10/10 positive; Alljoined +0.37 [0.26, 0.49], 19/19. No THINGS person's quadratic fit bent down, so no plateau was observed within the measured range; this does not support extrapolation beyond 5000 images. Calibration on 5000 images reached 73.5% [71.0, 75.7] of the full-recording own-data accuracy on THINGS.

## Embedding-level correction

Honest ridge, with its setting chosen by leave-one-out on the context, sits below no calibration at every size on both datasets (THINGS four-repetition 6.48 to 10.64, Alljoined four-repetition 1.35 to 2.39). kNN is also below no calibration at every size. Fine-tuning beats ridge at every k (all Holm p at most 0.027).

Even picking the ridge setting in hindsight, using the test set, adds little:

| | No calibration | k=1000 | k=5000 | All 16,540 |
|---|---|---|---|---|
| THINGS four-repetition | 11.73 | 12.22 | 12.92 | 13.71 |
| THINGS averaged | 28.12 | 29.13 | 30.18 | 30.80 |
| Alljoined four-repetition | 2.56 | 2.86 | 3.11 | 3.32 |
| Alljoined averaged | 7.58 | 8.82 | 9.05 | 9.66 |

So the gain lives in the encoder, not the final embedding. This is the indirect evidence against in-context decoding on embeddings.

Ridge at k=25 scores higher than at k=50-100 on both datasets. I did not investigate why; it may come from the setting selection at very small k.

## Controls (seed 0)

| | THINGS four-repetition | THINGS averaged | Alljoined four-repetition | Alljoined averaged |
|---|---|---|---|---|
| k=1000 true | 17.18 | 47.00 | 2.89 | 10.24 |
| k=1000 shuffled labels | 5.77 | 12.35 | 1.77 | 5.37 |
| k=1000 another person's context | 7.61 | 21.40 | 1.59 | 4.45 |
| k=5000 true | 23.83 | 56.60 | 4.20 | 14.66 |
| k=5000 shuffled labels | 2.47 | 4.00 | 1.56 | 4.37 |
| k=5000 another person's context | 8.00 | 21.25 | 1.67 | 4.58 |

- True beats both controls in every cell (Holm p at most 0.016).
- Noise as input scores 0.55% on both datasets, against 0.5% chance.
- Adapting to one person lowers another person's averaged score: THINGS 40.0 to 28.5 (k=1000) and 26.6 (k=5000); Alljoined 11.47 to 6.97 and 7.00. That other person was in the encoder's training set.

## What the decoder reads (descriptive)

**Similarity-structure match (Spearman, no calibration, mean over people):**

| Reference space | THINGS old | THINGS new | THINGS fine-tuned | Alljoined old | Alljoined new | Alljoined fine-tuned |
|---|---|---|---|---|---|---|
| Pixels | 0.052 | 0.056 | 0.073 | 0.013 | 0.017 | 0.018 |
| L4 | 0.294 | 0.298 | 0.303 | 0.183 | 0.176 | 0.189 |
| L8 | 0.317 | 0.319 | 0.327 | 0.198 | 0.194 | 0.207 |
| L12 | 0.320 | 0.320 | 0.341 | 0.202 | 0.204 | 0.217 |
| L16 | 0.299 | 0.293 | 0.326 | 0.188 | 0.195 | 0.205 |
| L24 | 0.208 | 0.203 | 0.229 | 0.128 | 0.136 | 0.142 |
| L32 | 0.174 | 0.170 | 0.197 | 0.111 | 0.119 | 0.123 |
| Final | 0.175 | 0.172 | 0.203 | 0.113 | 0.122 | 0.125 |

- The profile is nearly the same for both targets. The predictions from the old target already matched layer 12 best, so the new target did not change what the decoder picks up. One reading is that it lets training aim at what EEG can carry; that reading is an interpretation, not a measurement.
- The match is a plateau from L4 to L16, peaking at L8-L12. L4 is almost as high, so "mid-level" should be worded with care: low and mid levels are not separated here.
- Pixels are far lower, but 64x64 raw pixels are a crude low-level reference.

**Are wrong guesses related in meaning?** Wrong guesses are more similar to the true image than a random pair, in standard deviations of pair similarity (new target, then fine-tuned at k=1000). In final CLIP space: THINGS 0.72, 1.04; Alljoined 0.39, 0.52. In pixels: THINGS 0.30, 0.34; Alljoined 0.07, 0.12.

## Where and when (descriptive, post hoc for timing)

**Electrodes, averaged test, no calibration, new target:**

| Removed | THINGS | Alljoined |
|---|---|---|
| None | 27.95 | 7.58 |
| Occipital | 3.60 | 3.03 |
| Parietal | 19.60 | 5.16 |
| Central | 28.05 | 7.53 |
| Frontal | 27.60 | 7.24 |
| Temporal L / R | 26.95 / 25.75 | no such group |

**Time, four-repetition test, points lost when one window is blanked, new target:**

| Window (ms) | 0-100 | 100-200 | 200-300 | 300-400 | 400-600 | 600-800 |
|---|---|---|---|---|---|---|
| THINGS | 2.93 | 8.56 | 8.02 | 4.60 | 3.15 | 1.17 |
| Alljoined | 0.11 | 1.12 | 0.86 | 0.86 | 0.63 | 0.16 |

- The planned keep-one-window analysis is uninformative. It sits near chance (THINGS 0.65 to 1.90, Alljoined 0.45 to 1.26), because an encoder trained on the full epoch cannot use one window alone.
- **Warning on the blanked windows.** On THINGS, blanking 0-100 ms costs 2.93 points for all 10 people, and a visual response should barely have reached cortex by then. I have not explained this. Blanking may itself disturb the encoder, so these drops are an upper bound on what each window carries. Compare windows with each other, not with zero.
- The electrode map for Alljoined (`fig_topomap`) spans about 1 point, and one query on the averaged test is 0.5 points per person. Treat its detail as noise. Only the occipital peak is supported, by the group table above.

## Sensitivity to earlier looks at the data

- **Flaw in the plan.** Removing subs 1 and 10 leaves 8 people. The smallest possible Wilcoxon p is then 0.0078, and Holm over the 16 budget tests puts the smallest corrected p at 0.125. So the planned test **cannot** reach significance at any k. I did not change the correction after seeing this. The target test is unaffected (family of 2, Holm p=0.016).
- **Without subs 1 and 10 (8 people), four-repetition:** target +5.39, 8 of 8. Gains: k=200 +1.51 (7 of 8), k=500 +3.20, k=1000 +5.57, k=5000 +12.23 (8 of 8 from k=500). These match the full group.
- **Never-inspected subs 6-9 (4 people), four-repetition:** no calibration 12.30, target +6.34, k=200 +1.82, k=5000 +13.20, all 4 of 4. No sign that earlier looks inflated the result. Four people cannot give a significant test (smallest p 0.125).
- **Alljoined** played no part in choosing the target or settings. Only sub-01 had been looked at.

## Comparison with published work

These figures come from an earlier literature review. They use different preprocessing and encoders, and **every one needs rechecking against the source before citing**.

| Condition | Ours (THINGS, averaged) | Published |
|---|---|---|
| Strict leave-one-person-out, mid-layer or similar | 28.12 [25.08, 31.43] | Shallow Alignment 19.0-21.8; ProtoEEG 22.0; SAMGA rerun 26.22; NICE encoder in SCORE 27.60; SAMGA claim 34.4 |
| Transductive CSLS | 39.20 | SAMGA 35.78; with recovery-aware training 39.08 |
| Label-free recovery | Procrustes-MNN 30.58 | SCORE 53.23, falling to 17.03 with distractors |
| Within-person, full recording | 70.30 (long) | 62.0-91.3 in stronger recent papers; NEAR base 83.4 |
| Within-person, 4 repetitions | 32.52 (long) | NEAR base 43.2 |
| Alljoined within-person, 4 repetitions / all | 4.27-4.77 / 14.34-16.63 | NEAR base 2.85 / 14.30 |
| New-person accuracy against labelled images | Tables 1 and 2 | No retrieval curve found in my searches |

- Ours is at the top of the credible strict band, not a record.
- The worrying CSLS jump seen on two people (+19, +16.5) came down to +11.08 across 10 people, close to the +9.56 reported on SAMGA.
- Newer work may have appeared: recheck SCORE, NEAR and similar before Nov 20.

## Limits to state in the paper

- In-context decoding was run on one person with the old target only.
- SCORE is not reimplemented, so it stays an open threat on the new target.
- Data are 100 Hz, 0-800 ms, unlike the 250 Hz, 0-1000 ms common elsewhere.
- Alljoined has one seed. THINGS old-target and control results have one seed.
- Stimulus time excludes setup and breaks, so real sessions take longer.
- Contexts are images drawn at random from a person's whole training recording, and test trials come from the same recordings. This does not test a short calibration block recorded on one day and used on another.
- Contamination, from the plan: sub-10 was the validation person that selected the layer, sub-01 guided fine-tune settings, subs 2-5 were in the earlier 4-person confirmation.
- At k=5000 fine-tuning took about 138 s on THINGS against 13 s at k=2000. This is probably the 6 GB GPU running out of memory, and it does not affect accuracy.

## Figures (`results/paper/figures/`, PDF and PNG)

| File | Shows | Caption note |
|---|---|---|
| `fig_benchmark` | One fold of the benchmark | Diagram, no data |
| `fig_calibration_curves` | Accuracy against budget, both tests, both datasets | Shading is the 95% CI over people. Hollow triangle and dotted line are post hoc |
| `fig_target_comparison` | Each person, old vs new target | Blue improved, orange got worse, black is the mean |
| `fig_person_gain` | Each person's gain against k | Shows people who do not gain |
| `fig_controls` | True vs shuffled vs another person's context | Dotted line is chance |
| `fig_reading_profile` | Match to image-model layers | Descriptive |
| `fig_time_windows` | Points lost per blanked window | Post hoc. See the 0-100 ms warning |
| `fig_topomap` | Points lost per electrode | Colour scales differ by panel. See the Alljoined warning |

## Tables (`results/paper/tables/`)

- **LaTeX, ready for the paper:** `budget_{dataset}.tex`, `scoring_{dataset}.tex`.
- **Tests:** `tests_{dataset}.csv` (planned), `tests_posthoc_{dataset}.csv`, `tests_things_eeg2_without_looked_at.csv`, `tests_things_eeg2_untouched.csv`.
- **Numbers:** `curve_{dataset}.csv` (top-1, top-5, mean rank for every method), `per_person_{dataset}.csv`, `long_{dataset}.csv` (every score), `by_seed_things_eeg2.csv`, `numbers.json`.
- **Analyses:** `controls_`, `reading_`, `occlusion_`, `windows_`, `oracle_`, `timing_`, `adapt_`.

To regenerate all of it: `python -m src.run bench_report`.
