# Post hoc: agreement of the box-derived bottom-edge excursion with the reference

**Status.** Post hoc. Defined on 2026-11-30, after the test results of this study were known; no plan was written beforehand. Not part of `PRESPEC.md`, and none of its sentences or results change. Descriptive only: no intervals are computed.

## What

The rise of the bottom edge of the left-ventricle box from end-diastole to end-systole is a box-derived, MAPSE-like quantity; it is not MAPSE. `results/test/metrics.json` gives its mean absolute error per model. This analysis adds a Bland-Altman summary of the same per-view values (100 test views):

- `bias_mm`: mean of box-derived minus reference, in mm;
- `sd_mm`: standard deviation of those differences (ddof = 1);
- `limits_mm`: the 95% limits of agreement, bias plus or minus 1.96 SD, and `half_width_mm` = 1.96 SD;
- `n_outside_limits`: the number of views whose difference lies outside the limits;
- `pearson_r`: Pearson correlation of box-derived and reference values;
- `mean_abs_difference_mm`: must equal `bottom_excursion_mm_mae` of `results/test/metrics.json` (self-check; otherwise nothing is written).

Also stored, as `view_counts`: for each model the number of views whose absolute difference exceeds 5 mm, and for the vision-tower run against VLM-A the number of views where VLM-A's absolute difference is larger, smaller or equal.

It is computed for VLM-A at 6 epochs, the vision-tower run, the detector and the U-Net, and for the average-rise baseline of `posthoc/contraction_contrasts/` (one constant per view type, fitted on the training patients). For the image-blind box, which does not move, only the bias is given.

## Method

The per-view values come through the frozen analysis path: the data and prediction objects of `scripts/analyze.py` and the pair loop of `Analysis.contraction` (`fth.figures.excursion_by_view`, the values the evidence figure plots). A view without a predicted box at end-diastole or end-systole would be excluded for that model; on the test set none is.

## Run

It reads the test session's prediction files (`predictions/test/`, laid out by `reproduce/rebuild_inputs.py` in `data/reproduce/test/out` together with the frame index rebuilt from CAMUS) and the CAMUS headers. It reads the test split, so the caller sets the repository's unseal flag; no model is run:

```
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/agreement/analyze.py [--results-dir data/reproduce/test/out] [--out posthoc/agreement/results]
```

Output: `results/agreement.json`. Tests: `.venv/bin/python -I -m pytest posthoc/agreement/tests`; the full run is tested only when the caller has set the flag and the inputs are present.
