# Experiments on our own data (2026-11-03)

All numbers are top-1 % for 200-way retrieval in leave-one-subject-out on THINGS-EEG2, measured on an RTX 3060 Laptop GPU.
"Averaged" = all ~80 repetitions per test image, 200 queries (standard benchmark). "Realistic" = 4 repetitions per query, 4000 queries (same signal-to-noise as a training image).
"Plain" = cosine. "CSLS" = hubness correction using the whole query set (transductive). "Bank" = hubness correction using the person's unlabelled training EEG, which works one query at a time.
These are exploratory results, on 1-5 people, one encoder seed. None is the final full-matrix result.

## Original design
Target = final CLIP ViT-H-14 output. Encoder = NICE-style TSConv, 63 channels, 100 Hz, 0-800 ms, concepts A only, 40 epochs. Sub-01:
- Zero-shot: averaged 12.5, realistic 6.65. CSLS: 16.0 and 7.25.
- In-context decoder (ICL): identical to zero-shot at every k up to 200. It memorised its training data, so the best checkpoint was step 0. Shuffled-context and wrong-subject controls scored exactly the same.
- Oracle-alpha identity-prior ridge on the final embedding: at most 15.0 averaged and 6.68 realistic, even with all 16,540 images. Plain centred ridge was far worse (at most 5.67 and 2.27).
- Whole-encoder fine-tune: 50 images 15.0/6.02, 200 images 15.5/5.75, 1000 images 20.0/7.27, 5000 images 22.0/9.83 (averaged/realistic).

## Fixes that did not help (sub-01, old target)
- Test-time only: AdaBN, per-subject z-score, Euclidean alignment. None improved the realistic test; EA lowered it to about 5.8.
- Retraining: z-score, EA, 17 posterior channels. Realistic plain 6.45, 6.10, 5.58 against base 6.65. Using all concepts: 7.0.
- Ensemble of 4 encoders: realistic plain 6.15, averaged CSLS 18.5.
- Low-rank input adapter x + U V^T x (rank 2 or 8), hindsight best step: little or no gain at k up to 200, about 7.5 realistic at k=1000.
- Partial-layer fine-tune grid (projection, spatial, spatial+post; stopped before the "all" layers): at k=1000 about 8.0 realistic at best; at k up to 200, no gain.
- Sinkhorn one-to-one matching: averaged 23.0 but realistic 7.17. It assumes one query per gallery image, which leaks test-set structure.

## Target-layer scan (the fix that worked)
Selection was nested: encoders trained on 8 subjects, 20 epochs, concepts A. The layer was picked on a 9th person, on unseen concepts, not on the test set. Validation-person score: final 7.78; L12 mean 14.25; L16 mean 14.03; L20 mean 11.38; L8 mean 11.35; L24 mean 9.60; L28 mean 9.43; CLS tokens 8.73-10.18; L12 mean centred 15.05; L16 mean centred 14.95; L12 PCA256 14.58; L12 PCA256 whitened 13.15; **L12+L16 means, each centred on training images, concatenated: 16.78** (chosen).

## Confirmation on four people not used in the choice (subs 2-5; settings frozen; 20 epochs, 8 subjects)
Mean final target vs new target, paired difference +- SE, wins:
- Validation person: 7.71 vs 16.80, +9.09 +- 0.24, 4/4
- Averaged plain: 11.25 vs 19.50, +8.25 +- 1.27, 4/4
- Averaged CSLS: 15.25 vs 25.25, +10.00 +- 2.23, 4/4
- Realistic plain: 5.09 vs 8.32, +3.23 +- 0.30, 4/4
- Realistic CSLS: 5.39 vs 9.25, +3.86 +- 0.55, 4/4

## Calibration curve on the new target (9 training subjects, all concepts, 40 epochs)
Whole-encoder fine-tune, 100 steps, lr 1e-4, with its own early stopping on a 20% split of the context. Means over 3 context draws up to k=1000, 1 draw above. Stimulus time assumes 200 ms per image and 4 repetitions, stimulus only.

| k | Stimulus time | Sub-01 averaged plain / CSLS | Sub-01 realistic plain / CSLS | Sub-02 averaged plain / CSLS | Sub-02 realistic plain / CSLS |
|---|---|---|---|---|---|
| 0 | 0 | 22.0 / 41.0 | 10.70 / 11.88 | 28.0 / 44.5 | 12.40 / 14.17 |
| 25 | 20 s | 23.33 / 40.33 | 10.41 / 11.83 | 31.67 / 44.67 | 11.98 / 13.67 |
| 50 | 40 s | 24.83 / 42.17 | 10.34 / 12.17 | 29.33 / 44.17 | 12.36 / 13.77 |
| 100 | 80 s | 24.83 / 42.67 | 10.70 / 12.32 | 30.67 / 46.0 | 11.78 / 13.53 |
| 200 | 2.7 min | 29.0 / 44.83 | 10.81 / 12.23 | 33.83 / 48.83 | 11.61 / 13.33 |
| 500 | 6.7 min | 35.0 / 50.17 | 12.45 / 13.58 | 34.33 / 53.0 | 12.65 / 14.40 |
| 1000 | 13 min | 44.0 / 59.5 | 14.58 / 16.21 | 44.17 / 60.5 | 15.41 / 16.93 |
| 2000 | 27 min | 55.0 / 70.0 | 18.27 / 19.35 | 48.0 / 63.5 | 17.50 / 19.80 |
| 5000 | 67 min | 57.0 / 70.5 | 21.48 / 23.65 | 54.5 / 73.0 | 21.65 / 24.60 |

Bank hubness correction (no test queries), zero-shot: sub-01 33.5 averaged, 12.0 realistic; sub-02 40.0 averaged, 14.2 realistic.

Oracle-alpha identity-prior ridge on the new embedding: still almost nothing. Sub-01 realistic 10.81-11.14 for k up to 5000, 12.5 at all 16,540; sub-02 12.58-12.75 at every k. So the gain lives in the encoder, not the final embedding, and the original in-context embedding design has no signal to exploit.

## Controls (sub-01, new target)
- Shuffled labels: k=1000 averaged plain 11.5 (true labels 44.0), realistic 5.17 (true 13.9). k=5000 averaged 1.0 (true 57.0), realistic 1.43 (true 21.48).
- Person-specificity: adapting to sub-01 lowers sub-02's averaged plain score from 41.0 to 31.0 (k=1000) and 30.0 (k=5000). Caveat: sub-02 was in that encoder's training set.
- Other fine-tune settings on sub-01 (steps 300 and/or lr 3e-4) were all worse than steps 100, lr 1e-4, except where roughly equal, so the default was kept.

## Label-free landmark alignment on the new target (zero-shot encoders, subs 1 and 2)
Our Procrustes-MNN, a simplified relative of SCORE, not a reimplementation. Top-1 sub-01 / sub-02.
- Averaged: plain 22.0 / 28.0; CSLS 41.0 / 44.5; centred CSLS 33.5 / 37.0; Procrustes-MNN 27.0 / 33.5.
- Realistic: plain 10.70 / 12.40; CSLS 11.88 / 14.17; centred CSLS 10.93 / 13.53; Procrustes-MNN 7.92 / 11.18.

## Limits
- Sub-01 influenced tuning. Sub-02 appeared in the 4-person confirmation, but the new-target curve is one further run. Two people are not a result.
- One encoder seed. 200 averaged queries give a standard error of about 2.5-3.5 points per person.
- Low-level image layers raise the question of what the decoder is really reading (low-level visual features rather than semantics). Reviewers may ask; a semantic vs low-level breakdown would answer it.
- Preprocessed data is 100 Hz, 0-800 ms, unlike the 250 Hz, 0-1000 ms common in published work.

## Alljoined, one fold (sub-01, new target, all concepts, 40 epochs, 18 training subjects)
Encoder 615 s, curve about 263 s. Averaged plain / CSLS, realistic plain / CSLS:
- k=0: 9.5 / 11.0, 2.60 / 2.50
- k=200: 9.17 / 12.33, 2.77 / 2.65
- k=1000: 9.5 / 14.17, 2.83 / 2.59
- k=2000: 12.0 / 18.0, 3.45 / 3.20
- k=5000: 13.0 / 20.0, 3.70 / 3.62
No final-target comparison has been run on Alljoined yet.

## Superseded by the full benchmark (2026-11-04)

The numbers above are exploratory, on 1-5 people. Final results across 10 THINGS-EEG2 people (3 seeds) and 19 Alljoined people (1 seed) are in `results/paper/RESULTS.md`. Two things changed from these notes:
- The within-person reference with 1240 steps was too low on THINGS-EEG2. With 6200 steps it reaches 70.30 averaged and 32.52 realistic, above fine-tuning at 5000 images.
- The large CSLS jump on two people (+19, +16.5) came down to +11.08 across 10 people.
