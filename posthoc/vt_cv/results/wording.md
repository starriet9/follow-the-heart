# Post hoc: 5-fold cross-validation of the vision-tower recipe

Post hoc (posthoc/vt_cv/PLAN.md), not part of PRESPEC.md; reported after the test-set sentences of PRESPEC.md section 5, none of which it changes or replaces.

In a post hoc 5-fold cross-validation of the vision-tower recipe over the 400 training patients (planned after the test results were known), vision-tower minus main recipe on the patient-specific part is 0.178 (95% interval [0.124, 0.230]; patient sampling only, the five fold models taken as fixed). In this post hoc analysis the vision-tower fold models followed more than the main-recipe fold models.

Limits: the fold models are trained on 320 patients, not 400; the patients are training patients of this study; the interval ignores that the training sets of the folds overlap and that one seed per fold was trained.

## Also reported (post hoc)

| contrast | chamber | mean IoU | centered R_sys | uncentered R_sys |
|---|---|---|---|---|
| vision-tower - main recipe, ep6 | LV | 0.079 [0.074, 0.085] | 0.178 [0.124, 0.230] | 0.145 [0.117, 0.174] |
| vision-tower - main recipe, ep6 | LA | 0.124 [0.115, 0.133] | 0.138 [0.056, 0.225] | 0.139 [0.096, 0.187] |
| U-Net - vision-tower, ep6 | LV | 0.016 [0.012, 0.019] | -0.003 [-0.036, 0.029] | 0.007 [-0.009, 0.023] |
| U-Net - vision-tower, ep6 | LA | 0.007 [-0.001, 0.014] | -0.025 [-0.087, 0.036] | 0.017 [-0.014, 0.046] |
| detector - vision-tower, ep6 | LV | 0.014 [0.010, 0.017] | -0.033 [-0.070, 0.003] | -0.009 [-0.026, 0.008] |
| detector - vision-tower, ep6 | LA | 0.009 [0.004, 0.015] | -0.071 [-0.137, -0.004] | -0.059 [-0.106, -0.015] |
| vision-tower - main recipe, ep3 | LV | 0.080 [0.076, 0.086] | 0.180 [0.127, 0.234] | 0.165 [0.135, 0.196] |
| vision-tower - main recipe, ep3 | LA | 0.125 [0.116, 0.135] | 0.141 [0.051, 0.235] | 0.145 [0.092, 0.200] |
| U-Net - vision-tower, ep3 | LV | 0.025 [0.021, 0.028] | 0.020 [-0.014, 0.057] | 0.019 [0.001, 0.037] |
| U-Net - vision-tower, ep3 | LA | 0.017 [0.010, 0.024] | 0.013 [-0.054, 0.080] | 0.057 [0.024, 0.090] |
| detector - vision-tower, ep3 | LV | 0.023 [0.019, 0.026] | -0.010 [-0.049, 0.030] | 0.003 [-0.016, 0.021] |
| detector - vision-tower, ep3 | LA | 0.020 [0.014, 0.025] | -0.033 [-0.104, 0.039] | -0.019 [-0.070, 0.030] |

Per fold (point estimates; vision-tower minus main recipe, ep6, LV centered R_sys): fold0 0.206, fold1 0.232, fold2 0.149, fold3 0.211, fold4 0.102.
