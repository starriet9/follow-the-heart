# Post hoc analysis: 5-fold cross-validation of the vision-tower recipe

**Status.** Planned on 2026-11-28, after the test results of this study were known and before any model of this analysis was trained. It is not part of `PRESPEC.md`. Everything it produces is labeled post hoc.

## Why

On the test set (50 patients) the vision-tower run minus the main recipe is 0.083 (95% interval [−0.048, 0.212]) on the patient-specific part of the ED-to-ES change of the left ventricle (centered R_sys), which is not separated; it is 0.085 [0.072, 0.096] on LV mean IoU and 0.133 [0.011, 0.256] on R_warp. The pre-specified cross-validation (400 training patients) covers the main recipe, the detector and the U-Net, but not the vision-tower recipe. This analysis adds the vision-tower recipe to that cross-validation, so that the same contrast is estimated on 400 patients.

## What is trained

For each of the five folds of `PRESPEC.md` section 1 (fold k holds out the training patients at 0-based position p with p mod 5 = k), one model of the vision-tower recipe: as VLM-A-vt (LoRA on the language model and on the vision tower, projector frozen, seed 0), trained on the other 320 patients in two stages of 3 epochs (960 optimizer steps each), with the prompt, the prepared data and the inference settings of the freeze commit. Each fold model is run on the clean ED and ES frames of its 80 held-out patients after 3 and after 6 epochs. No validation or test patient is used.

The code is the freeze commit plus one patch (`pod.patch`, added to this folder with the code of this analysis); the files of the freeze commit are not changed in the repository. The GPU type may differ from that of the pre-specified folds; the type used is recorded with the results.

## Analysis

As the cross-validation analysis of `PRESPEC.md` section 3: out-of-fold predictions pooled over the five folds; mean IoU differences with each fold's own prior; for centered R_sys, predicted and true changes centered per fold, view and edge, numerator and denominator summed over folds; bootstrap of patients within each fold, 2,000 resamples, seed 0, the same patients for both models of a contrast; percentile 95% intervals; the interpretability rule of section 3 with the pooled out-of-fold mean IoU.

Contrast of interest (training length 6 epochs for both recipes): **vision-tower fold models minus main-recipe fold models, LV centered R_sys.**

Also reported, in one table: the same contrast on LV mean IoU; U-Net minus vision-tower and detector minus vision-tower on both quantities; all of these for the left atrium, for uncentered R_sys and at 3 epochs; the five per-fold values.

## Reporting

- The result is reported whatever it is, always labeled post hoc, and always after the test-set sentences of `PRESPEC.md` section 5, none of which it changes or replaces.
- Sentence: "In a post hoc 5-fold cross-validation of the vision-tower recipe over the 400 training patients (planned after the test results were known), vision-tower minus main recipe on the patient-specific part is [d] (95% interval [lo, hi]; patient sampling only, the five fold models taken as fixed)." Then one sentence chosen by that interval. Above 0: "In this post hoc analysis the vision-tower fold models followed more than the main-recipe fold models." Includes 0: "In this post hoc analysis the two recipes were not separated." Below 0: "In this post hoc analysis the vision-tower fold models followed less than the main-recipe fold models."
- If the five folds are not all complete, the analysis is reported as not completed and no pooled number is given.
- Limits, stated with the result: the fold models are trained on 320 patients, not 400; the patients are training patients of this study; the interval ignores that the training sets of the folds overlap and that one seed per fold was trained.
