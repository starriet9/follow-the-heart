# Analysis summary (val split)

50 patients, 200 frames. Patient-level paired cluster bootstrap, 2000 resamples, seed 0, percentile 95% intervals. Responsiveness and box-derived contraction read "not interpretable" where the arm's mean IoU does not exceed the prior's.

## lv

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.562 [0.530, 0.592] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.570 [0.538, 0.599] | 0.007 [0.001, 0.014] | - | - | - |
| zeroshot | 0.135 [0.123, 0.148] | -0.427 [-0.463, -0.388] | not interpretable | not interpretable | not interpretable |
| lora_1ep | 0.741 [0.722, 0.760] | 0.179 [0.153, 0.205] | 0.440 [0.329, 0.545] | 0.298 [0.140, 0.458] | 0.460 [0.328, 0.584] |
| lora_3ep | 0.802 [0.787, 0.816] | 0.240 [0.212, 0.268] | 0.716 [0.626, 0.806] | 0.504 [0.331, 0.687] | 0.693 [0.596, 0.783] |
| unet | 0.894 [0.882, 0.905] | 0.332 [0.304, 0.360] | 0.958 [0.898, 1.008] | 0.808 [0.690, 0.908] | 0.964 [0.894, 1.009] |

## la

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.408 [0.369, 0.446] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.411 [0.372, 0.448] | 0.003 [-0.004, 0.009] | - | - | - |
| zeroshot | 0.067 [0.061, 0.074] | -0.341 [-0.377, -0.303] | not interpretable | not interpretable | not interpretable |
| lora_1ep | 0.629 [0.601, 0.657] | 0.222 [0.182, 0.262] | 0.465 [0.338, 0.597] | 0.461 [0.277, 0.649] | 0.607 [0.364, 0.846] |
| lora_3ep | 0.711 [0.688, 0.732] | 0.303 [0.261, 0.344] | 0.690 [0.591, 0.777] | 0.524 [0.367, 0.671] | 0.836 [0.679, 0.995] |
| unet | 0.854 [0.842, 0.865] | 0.446 [0.408, 0.484] | 0.892 [0.843, 0.937] | 0.766 [0.685, 0.844] | 1.055 [0.961, 1.191] |

## wall_l

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.281 [0.233, 0.325] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.285 [0.237, 0.329] | 0.004 [-0.007, 0.014] | - | - | - |

## wall_r

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.295 [0.251, 0.341] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.297 [0.254, 0.340] | 0.002 [-0.006, 0.010] | - | - | - |

## myo

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.660 [0.631, 0.687] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.664 [0.637, 0.689] | 0.004 [-0.002, 0.010] | - | - | - |
| zeroshot | 0.276 [0.252, 0.300] | -0.384 [-0.430, -0.337] | not interpretable | not interpretable | - |
| lora_1ep | 0.810 [0.794, 0.827] | 0.150 [0.127, 0.176] | 0.622 [0.502, 0.745] | 0.551 [0.346, 0.791] | - |
| lora_3ep | 0.862 [0.851, 0.872] | 0.202 [0.176, 0.229] | 0.778 [0.689, 0.864] | 0.641 [0.490, 0.815] | - |
| unet | 0.914 [0.905, 0.922] | 0.254 [0.227, 0.282] | 0.895 [0.840, 0.948] | 0.750 [0.662, 0.843] | - |

## Box-derived contraction (LV)

| arm | area change, ratio of means to truth | Spearman with truth | bottom-edge excursion MAE (mm) |
|---|---|---|---|
| prior | 0.000 [0.000, 0.000] | - | 7.76 [6.91, 8.57] |
| zeroshot | not interpretable | not interpretable | not interpretable |
| lora_1ep | 0.475 [0.355, 0.583] | 0.196 [-0.045, 0.407] | 4.77 [3.80, 5.96] |
| lora_3ep | 0.776 [0.670, 0.879] | 0.388 [0.182, 0.555] | 3.48 [2.53, 4.76] |
| unet | 1.000 [0.954, 1.046] | 0.820 [0.711, 0.893] | 1.10 [0.94, 1.28] |

## Precondition L and primary endpoints

Precondition L: not evaluable (arm not analyzed).

## Contrasts (A minus B)

| contrast | struct | metric | difference |
|---|---|---|---|
| unet-lora_3ep | lv | mean_iou | 0.091 [0.079, 0.105] |
| unet-lora_3ep | lv | r_sys_uncentered | 0.243 [0.169, 0.323] |
| unet-lora_3ep | lv | r_sys_centered | 0.304 [0.145, 0.449] |
| unet-lora_3ep | lv | r_warp_110 | 0.271 [0.165, 0.379] |
| unet-lora_3ep | la | mean_iou | 0.144 [0.124, 0.163] |
| unet-lora_3ep | la | r_sys_uncentered | 0.202 [0.109, 0.297] |
| unet-lora_3ep | la | r_sys_centered | 0.241 [0.089, 0.399] |
| unet-lora_3ep | la | r_warp_110 | 0.219 [0.053, 0.391] |
| unet-lora_3ep | myo | mean_iou | 0.052 [0.042, 0.061] |
| unet-lora_3ep | myo | r_sys_uncentered | 0.116 [0.056, 0.177] |
| unet-lora_3ep | myo | r_sys_centered | 0.109 [-0.042, 0.247] |
| unet-lora_1ep | lv | mean_iou | 0.152 [0.135, 0.170] |
| unet-lora_1ep | lv | r_sys_uncentered | 0.518 [0.411, 0.624] |
| unet-lora_1ep | lv | r_sys_centered | 0.511 [0.329, 0.683] |
| unet-lora_1ep | lv | r_warp_110 | 0.504 [0.397, 0.616] |
| unet-lora_1ep | la | mean_iou | 0.225 [0.199, 0.251] |
| unet-lora_1ep | la | r_sys_uncentered | 0.427 [0.297, 0.551] |
| unet-lora_1ep | la | r_sys_centered | 0.305 [0.116, 0.489] |
| unet-lora_1ep | la | r_warp_110 | 0.447 [0.213, 0.710] |
| unet-lora_1ep | myo | mean_iou | 0.104 [0.088, 0.120] |
| unet-lora_1ep | myo | r_sys_uncentered | 0.273 [0.163, 0.388] |
| unet-lora_1ep | myo | r_sys_centered | 0.199 [-0.030, 0.413] |
| lora_3ep-lora_1ep | lv | mean_iou | 0.061 [0.048, 0.074] |
| lora_3ep-lora_1ep | lv | r_sys_uncentered | 0.276 [0.188, 0.369] |
| lora_3ep-lora_1ep | lv | r_sys_centered | 0.206 [0.011, 0.410] |
| lora_3ep-lora_1ep | lv | r_warp_110 | 0.233 [0.095, 0.371] |
| lora_3ep-lora_1ep | la | mean_iou | 0.081 [0.062, 0.100] |
| lora_3ep-lora_1ep | la | r_sys_uncentered | 0.225 [0.087, 0.365] |
| lora_3ep-lora_1ep | la | r_sys_centered | 0.063 [-0.150, 0.271] |
| lora_3ep-lora_1ep | la | r_warp_110 | 0.229 [-0.007, 0.473] |
| lora_3ep-lora_1ep | myo | mean_iou | 0.052 [0.040, 0.064] |
| lora_3ep-lora_1ep | myo | r_sys_uncentered | 0.156 [0.060, 0.261] |
| lora_3ep-lora_1ep | myo | r_sys_centered | 0.090 [-0.064, 0.256] |

GIF case rule (lora_3ep): 27 candidate A4C Good views; selected ratio 0.884.
