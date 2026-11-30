# Post hoc: an "average change for every patient" baseline for the bottom-edge excursion (test set, LV)

**Post hoc:** added on 2026-11-29, after the test results were known; not part of PRESPEC.md. Box-derived (MAPSE-like), not MAPSE. An interval that includes 0 is not separated.

Baseline: each test view gets the mean reference bottom-edge excursion of the training patients of its view type: 2CH 8.466 mm (400 views), 4CH 8.231 mm (400 views).

Test views: 100 (50 patients); reference excursion mean 7.774 mm, SD 2.997 mm.

| | mean absolute error, mm | 95% interval | pairs |
|---|---|---|---|
| average-change baseline | 2.310 | [1.870, 2.772] | 100 |
| vlm_a_ep6 | 3.986 | [3.189, 4.925] | 100 |
| vlm_a_vt_ep6 | 1.842 | [1.432, 2.273] | 100 |
| detector | 1.853 | [1.403, 2.335] | 100 |
| unet | 1.380 | [1.044, 1.753] | 100 |

| contrast (model minus baseline) | estimate, mm | 95% interval | includes 0 |
|---|---|---|---|
| vlm_a_ep6 - average_change_baseline | 1.676 | [0.781, 2.716] | no |
| vlm_a_vt_ep6 - average_change_baseline | -0.467 | [-1.074, 0.181] | yes (not separated) |
| detector - average_change_baseline | -0.457 | [-1.083, 0.223] | yes (not separated) |
| unet - average_change_baseline | -0.930 | [-1.505, -0.312] | no |

In-sample variant for comparison (test mean per view type: 2CH 7.675 mm, 4CH 7.872 mm): mean absolute error 2.270 mm.
