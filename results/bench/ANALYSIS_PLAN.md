# Analysis plan for the calibration-budget benchmark

Written on 2026-11-03, before the full runs started. Exploratory results on THINGS-EEG2 subs 1-5 and Alljoined sub-01 were already known; no other person's result on these settings had been seen.

## Runs
- THINGS-EEG2: all 10 people held out in turn, 3 seeds, a new encoder per seed.
- Alljoined-1.6M: all 19 usable people held out in turn, 1 seed.
- Fixed settings: `configs/bench.yaml`, `configs/model.yaml`. Target L12+L16 patch means, centred on training images. No setting changes after this point. If a change is ever needed it gets reported as a deviation here.

## Unit of analysis
One person. Seeds and context draws are averaged within a person first. Queries are never treated as independent samples.

## Primary measures
200-way top-1, plain cosine, on the four-repetition test (4 repetitions per query) and the averaged test (all repetitions). The four-repetition test is the one that speaks to real use. Top-5 and mean rank are reported as secondary.

## Planned tests
Wilcoxon signed-rank, two-sided, paired by person, Holm correction within each family and dataset. Each result also reports the mean, the mean paired difference, a bootstrap 95% CI over people, the number of people who improved, and the rank-biserial effect size.

1. **Target.** New vs old target, no calibration (seed 0, the only seed with the old target).
2. **Budget.** Fine-tune at each k vs no calibration. The smallest k that survives correction with a gain on the four-repetition test is the reported budget.
3. **Fine-tune vs from scratch.** At k = 1000, 2000, 5000, on the same images (seed 0).
4. **Fine-tune vs embedding correction.** Fine-tune vs ridge at k up to 2000.
5. **Controls.** True vs shuffled labels, and true vs another person's context, at k = 1000 and 5000 (seed 0).
6. **Across datasets.** Described side by side, not tested, because the people, hardware and channel counts all differ.

## Reported but not used for claims
- CSLS and Procrustes-MNN need all test queries at once, so they are reported as transductive and kept apart from methods that score one query at a time.
- Bank hubness correction needs no test queries but does use the person's unlabelled training EEG. Reported with the size of the bank.
- Ridge with hindsight alpha is an upper bound, not a method.
- Reading and occlusion analyses are descriptive.

## Known contamination, to report
- Sub-10 was the validation person who selected the layer on THINGS-EEG2, on training images of unseen concepts.
- Sub-01 was the held-out person in the fold where the layer was selected, and it guided the fine-tune settings.
- Subs 2-5 were used for the earlier 4-person confirmation of the target.
- Sensitivity checks: repeat tests 1 and 2 on THINGS-EEG2 without subs 1 and 10, and show subs 6-9 (never looked at) separately.
- Alljoined played no part in choosing the target or settings. Only sub-01 had been looked at.

## Other limits to state
- The in-context decoder was only run on one person with the old target. Its failure is supported across people only indirectly, by the hindsight ridge bound.
- SCORE itself is not reimplemented. Procrustes-MNN is a simplified relative.
- Data are 100 Hz, 0-800 ms.
- Stimulus time counts stimulus presentation only, not setup or breaks.

## Additions after the first fold (post hoc, labelled as such in the paper)
Decided on 2026-11-03 after inspecting sub-01 only. Nothing planned above was changed or removed.
- The planned keep-one-window timing analysis sat at chance (0.5-1%), so it cannot show timing. Added: accuracy with one window blanked.
- The planned from-scratch comparison uses 1240 gradient steps, against about 11,600 for the cross-person encoder, which could understate the within-person ceiling. Added: from-scratch with 6200 steps.

Decided on 2026-11-04, after the planned statistics were computed and after seeing the long run on sub-01 only:
- On sub-01 the long run moved from-scratch on all images from 46.0/20.35 to 76.5/30.63 (averaged/realistic), so the planned comparison did understate it. The planned tests are still reported as run, but any statement about the within-person reference uses the long runs.
- One-person check (`scripts/exploration/check_scratch_steps.py`, sub-01 only): 12,400 steps gave 76.5/30.73 on all images and 58.5/14.92 at k=5000 (6200 steps: 76.5/30.63 and 60.5/16.78), so 6200 stays. At 6200 steps k=1000 was 22.5/5.38 (planned 22.0/5.42) and k=2000 was 41.0/9.32 (planned 36.5/9.95), both well below fine-tune at those k, so these sizes were not rerun on everyone. That rests on one person.
- k=5000 was added to the long runs on Alljoined, to match THINGS-EEG2, because the comparison at k=5000 changed on sub-01.
- A sensitivity limit found when reading the planned output: with 8 people the smallest possible two-sided Wilcoxon p is 0.0078, and Holm over the 16 tests in the budget family (8 sizes, 2 test protocols) puts the smallest corrected p at 0.125. So the planned test of the budget without subs 1 and 10 cannot reach significance at any k, whatever the data. It is reported as a design flaw in the plan, with gains and person counts instead; the correction was not changed.

Decided on 2026-11-05, after all results were known, while writing the paper (post hoc and exploratory, labelled as such):
- Fine-tuning on k images against a bank of the same k unlabelled images, at k = 500, 2000 and 5000 (family P4, Holm within it).
- Spearman correlation, per dataset, between a person's accuracy with no calibration and their gain from fine-tuning. Unadjusted. Gain contains the starting accuracy, so these are partly arithmetic.
- Neither sets the budget or changes any planned test.

Decided on 2026-11-08, after an external review of the draft (post hoc, labelled as such):
- One-repetition queries at k = 0, 200, 1000 and 5000 for every person (seed 0, draw 0; family P5, Holm within it). The same rerun scores the 4-repetition test again, which checks that stored results reproduce.
- A second budget criterion, reported beside the planned one: the smallest k whose mean reaches 1.25 times the uncalibrated accuracy. The planned detection budget is unchanged.
- The "realistic test" is renamed "four-repetition test" in the paper; the data and code are unchanged.

Decided on 2026-11-09, after a second external review (post hoc, labelled as such):
- Cross-session calibration: queries from test trials of sessions 3-4 only; fine-tuning on the same k images averaged over their early-session (1-2) or late-session (3-4) repetitions; THINGS-EEG2 k = 1000, 2000; Alljoined-1.6M k = 1000, 2000, 5000; seed 0, draw 0 (family P6, Holm within it).
- Neighbour control on Alljoined-1.6M: single test trials scored against the previous and next image in their sequence, compared with chance (0.5%).
- Learning-curve summary: per-person slope of top-1 against log2 k for k >= 200, and the share of full-recording own-data accuracy reached at k = 5000.

Decided on 2026-11-09, after a third external review and after the first neighbour control was known (post hoc, labelled as such):
- Rank-based neighbour control on Alljoined-1.6M (`src/bench_neighbours.py`, same seed-0 encoders, no training): for lags -2, -1, +1 and +2 in the presentation sequence, eligibility counts (sequence boundary, not a gallery image, same image) and the neighbour's percentile among the non-target gallery images against one matched random non-target per trial. Wilcoxon paired by person, Holm over the four lags (family P8).
- The first neighbour control used metadata row labels as positions. Participant 6's released metadata has three rows out of label order, which shifted a few neighbours for that person. The rank-based control uses row positions. The first control's files are kept as stored and it is no longer reported in the paper.
