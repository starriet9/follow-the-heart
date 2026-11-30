# Post hoc paired contrasts of box-derived contraction quantities (test set, LV)

**Post hoc:** computed after the test results were known; not part of PRESPEC.md. Box-derived quantities (the bottom-edge excursion is MAPSE-like); not EF, FAC or MAPSE. An interval that includes 0 is not separated.

Self-check: the per-arm values of 90 estimates and interval ends reproduce results/test/metrics.json exactly (max |difference| 0.0e+00).

| contrast (first - second) | quantity | estimate | 95% interval | excludes 0 |
|---|---|---|---|---|
| vlm_a_vt_ep6 - vlm_a_ep6 | bottom_excursion_mm_mae | -2.143 | [-2.852, -1.499] | yes |
| vlm_a_vt_ep6 - vlm_a_ep6 | bottom_excursion_pearson_r | 0.235 | [0.108, 0.399] | yes |
| vlm_a_vt_ep6 - vlm_a_ep6 | area_change_spearman_with_truth | 0.327 | [0.167, 0.510] | yes |
| vlm_a_vt_ep6 - vlm_a_ep6 | patient_area_change_spearman_with_EF | 0.240 | [0.015, 0.473] | yes |
| vlm_a_vt_ep6 - vlm_a_ep6 | area_change_ratio_of_means | 0.087 | [-0.013, 0.190] | no (not separated) |
| unet - vlm_a_ep6 | bottom_excursion_mm_mae | -2.606 | [-3.345, -1.950] | yes |
| unet - vlm_a_ep6 | bottom_excursion_pearson_r | 0.240 | [0.099, 0.409] | yes |
| unet - vlm_a_ep6 | area_change_spearman_with_truth | 0.372 | [0.187, 0.585] | yes |
| unet - vlm_a_ep6 | patient_area_change_spearman_with_EF | 0.314 | [0.102, 0.541] | yes |
| unet - vlm_a_ep6 | area_change_ratio_of_means | 0.125 | [0.024, 0.234] | yes |
| detector - vlm_a_ep6 | bottom_excursion_mm_mae | -2.133 | [-2.968, -1.388] | yes |
| detector - vlm_a_ep6 | bottom_excursion_pearson_r | 0.132 | [-0.057, 0.333] | no (not separated) |
| detector - vlm_a_ep6 | area_change_spearman_with_truth | 0.278 | [0.100, 0.461] | yes |
| detector - vlm_a_ep6 | patient_area_change_spearman_with_EF | 0.266 | [0.034, 0.513] | yes |
| detector - vlm_a_ep6 | area_change_ratio_of_means | 0.101 | [-0.001, 0.212] | no (not separated) |
| unet - vlm_a_vt_ep6 | bottom_excursion_mm_mae | -0.463 | [-0.698, -0.226] | yes |
| unet - vlm_a_vt_ep6 | bottom_excursion_pearson_r | 0.005 | [-0.069, 0.072] | no (not separated) |
| unet - vlm_a_vt_ep6 | area_change_spearman_with_truth | 0.045 | [-0.029, 0.128] | no (not separated) |
| unet - vlm_a_vt_ep6 | patient_area_change_spearman_with_EF | 0.074 | [-0.037, 0.186] | no (not separated) |
| unet - vlm_a_vt_ep6 | area_change_ratio_of_means | 0.038 | [-0.005, 0.079] | no (not separated) |
| detector - vlm_a_vt_ep6 | bottom_excursion_mm_mae | 0.011 | [-0.361, 0.338] | no (not separated) |
| detector - vlm_a_vt_ep6 | bottom_excursion_pearson_r | -0.103 | [-0.204, 0.001] | no (not separated) |
| detector - vlm_a_vt_ep6 | area_change_spearman_with_truth | -0.049 | [-0.152, 0.046] | no (not separated) |
| detector - vlm_a_vt_ep6 | patient_area_change_spearman_with_EF | 0.026 | [-0.062, 0.126] | no (not separated) |
| detector - vlm_a_vt_ep6 | area_change_ratio_of_means | 0.014 | [-0.029, 0.055] | no (not separated) |
| vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6 | bottom_excursion_mm_mae | -1.696 | [-2.436, -1.014] | yes |
| vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6 | bottom_excursion_pearson_r | 0.174 | [0.028, 0.339] | yes |
| vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6 | area_change_spearman_with_truth | 0.211 | [0.075, 0.350] | yes |
| vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6 | patient_area_change_spearman_with_EF | 0.210 | [0.024, 0.415] | yes |
| vlm_a_vt_seed1_ep6 - vlm_a_seed1_ep6 | area_change_ratio_of_means | 0.122 | [0.028, 0.215] | yes |
