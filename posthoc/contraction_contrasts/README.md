# Post hoc: paired contrasts of box-derived contraction quantities

**Status.** Post hoc. Computed after the test results of this study were known; not part of `PRESPEC.md`, and none of its sentences or results change. Unlike `posthoc/vt_cv/`, no plan was written before this computation.

## What

`results/test/metrics.json` gives the box-derived contraction quantities of each arm with their own intervals, but no paired difference between arms. This analysis computes those differences on the test set (50 patients, apical two- and four-chamber views), for the left ventricle.

Quantities (all box-derived; the bottom-edge excursion is MAPSE-like; none of them is EF, FAC or MAPSE):

- `bottom_excursion_mm_mae`: mean absolute error of the bottom-edge (base-side) excursion between end-diastole and end-systole, in mm;
- `bottom_excursion_pearson_r`: Pearson r of predicted and reference bottom-edge excursion;
- `area_change_spearman_with_truth`: Spearman correlation of predicted and reference box-area change;
- `patient_area_change_spearman_with_EF`: Spearman correlation, over patients, of the predicted box-area change (mean over the patient's views) with the dataset's EF;
- `area_change_ratio_of_means`: mean predicted box-area change over mean reference box-area change.

Contrasts (first minus second): vision-tower run minus main recipe (`vlm_a_vt_ep6 - vlm_a_ep6`), U-Net minus main recipe, detector minus main recipe, U-Net minus vision-tower run, detector minus vision-tower run, and as a robustness row the second seeds of the two recipes (`vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6`).

## Method

- Per-pair values exactly as the test analysis (`scripts/analyze.py`, `Analysis.contraction`): the same data and prediction objects, the same pair loop, and the same definitions (`fth.metrics.area_change`, `bottom_excursion_mm`). A pair whose predicted box is missing at end-diastole or end-systole is excluded for that arm.
- The same patient bootstrap as the test analysis: `fth.stats.Bootstrap` over the 50 test patients in split-list order, 2,000 resamples, seed 0, percentile 95% intervals, the same statistic functions.
- A contrast is the first arm minus the second on the same resamples (paired). An interval that includes 0 is not separated.
- Self-check first: the per-arm estimates, interval ends and counts of non-finite resamples must reproduce `results/test/metrics.json` exactly; otherwise nothing is written. On the saved run all 90 values agree exactly.

## Run

The analysis reads the inputs of the test analysis and runs no model: the test session's prediction files (`predictions/test/`) and the test frame index, which `reproduce/rebuild_inputs.py` rebuilds from a CAMUS download into `data/reproduce/test/out`, and the CAMUS NIfTI headers. It reads the test split, so the caller sets the repository's unseal flag:

```
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/analyze.py \
    [--results-dir data/reproduce/test/out] [--metrics results/test/metrics.json] \
    [--out posthoc/contraction_contrasts/results]
```

Outputs: `results/contrasts.json` (every record marked post hoc, with the self-check) and `results/contrasts.md` (the table). Tests: `.venv/bin/python -I -m pytest posthoc/contraction_contrasts/tests` (the full-run test is skipped where the test session's inputs are absent).

## Added on 2026-11-29: an average-change baseline for the bottom-edge excursion

**Status.** Post hoc. Added on 2026-11-29, after the test results were known, after an independent reading pointed out that the image-blind box is not the baseline for this quantity: it does not move, so its error is the rise itself. The study's own control for "responds to this patient" is a predictor that gives every patient the average change, and this addition gives its error. Not part of `PRESPEC.md`; no plan was written before it.

**What.** Every test view is predicted by one constant per view type (two- and four-chamber): the mean reference bottom-edge excursion of the 400 training patients of that view type. The constants are fitted on the training split only, like the image-blind box. They use the same function (`fth.metrics.bottom_excursion_mm`), the same reference boxes (the frame index built by `scripts/build_index.py`) and the same pixel spacing (the NIfTI header of the end-diastolic frame) as the test analysis. The error is the mean absolute error over the 100 test views of the analysis; no view is dropped because a model lacks a box. The interval comes from the same patient bootstrap as above, with the two constants held fixed. Each model minus the baseline is computed on the same resamples, and an interval with an end at 0 counts as including 0. Also reported: the training constants and view counts, the test reference mean and SD, and for comparison an in-sample variant that uses the test mean per view type.

**Run.** In addition to the inputs above, this needs the training frame index `data/derived/index_trainval.json`. It is not in this repository; `reproduce/rebuild_inputs.py` (or `scripts/build_index.py --split train val`) rebuilds it from a CAMUS copy.

```
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/average_change_baseline.py \
    [--results-dir data/reproduce/test/out] [--train-index data/derived/index_trainval.json] \
    [--out posthoc/contraction_contrasts/results]
```

Outputs: `results/average_change_baseline.json` and `results/average_change_baseline.md`. The model errors must reproduce `results/test/metrics.json` exactly, otherwise nothing is written. Tests: `tests/test_average_change_baseline.py`.
