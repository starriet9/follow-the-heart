# Analysis summary (test split)

50 patients, 200 frames. Patient-level paired cluster bootstrap, 2000 resamples, seed 0, percentile 95% intervals. Responsiveness and box-derived contraction read "not interpretable" where the arm's mean IoU does not exceed the prior's.

## lv

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.582 [0.551, 0.614] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.586 [0.552, 0.620] | 0.004 [-0.006, 0.013] | - | - | - |
| zeroshot | 0.055 [0.045, 0.066] | -0.527 [-0.557, -0.497] | not interpretable | not interpretable | - |
| vlm_a_ep3 | 0.787 [0.768, 0.806] | 0.205 [0.179, 0.230] | 0.837 [0.739, 0.943] | 0.608 [0.456, 0.745] | 0.605 [0.515, 0.702] |
| vlm_a_ep6 | 0.789 [0.772, 0.806] | 0.206 [0.180, 0.232] | 0.890 [0.785, 0.997] | 0.649 [0.467, 0.812] | 0.573 [0.465, 0.684] |
| vlm_a_seed1_ep3 | 0.787 [0.767, 0.808] | 0.204 [0.180, 0.229] | 0.844 [0.731, 0.960] | 0.640 [0.474, 0.809] | 0.576 [0.479, 0.679] |
| vlm_a_seed1_ep6 | 0.798 [0.781, 0.815] | 0.216 [0.191, 0.240] | 0.848 [0.759, 0.943] | 0.659 [0.532, 0.784] | 0.661 [0.570, 0.751] |
| vlm_a_vt_ep3 | 0.867 [0.856, 0.878] | 0.284 [0.254, 0.316] | 0.891 [0.828, 0.953] | 0.729 [0.592, 0.859] | 0.681 [0.639, 0.725] |
| vlm_a_vt_ep6 | 0.873 [0.863, 0.883] | 0.291 [0.263, 0.320] | 0.903 [0.851, 0.952] | 0.733 [0.602, 0.842] | 0.707 [0.660, 0.753] |
| vlm_a_vt_seed1_ep3 | 0.866 [0.855, 0.876] | 0.284 [0.255, 0.314] | 0.921 [0.872, 0.971] | 0.789 [0.659, 0.907] | 0.614 [0.553, 0.670] |
| vlm_a_vt_seed1_ep6 | 0.873 [0.862, 0.884] | 0.290 [0.262, 0.320] | 0.895 [0.848, 0.942] | 0.733 [0.605, 0.846] | 0.674 [0.629, 0.714] |
| vlm_b_ep3 | 0.723 [0.699, 0.747] | 0.140 [0.117, 0.164] | 0.574 [0.452, 0.702] | 0.404 [0.246, 0.571] | 0.349 [0.230, 0.476] |
| vlm_b_ep6 | 0.714 [0.689, 0.739] | 0.131 [0.106, 0.156] | 0.558 [0.429, 0.687] | 0.395 [0.211, 0.589] | 0.310 [0.166, 0.466] |
| vlm_c_ep3 | 0.780 [0.760, 0.800] | 0.198 [0.175, 0.221] | 0.804 [0.711, 0.901] | 0.602 [0.447, 0.745] | 0.586 [0.505, 0.680] |
| vlm_c_ep6 | 0.791 [0.770, 0.810] | 0.208 [0.183, 0.233] | 0.788 [0.699, 0.884] | 0.527 [0.376, 0.682] | 0.566 [0.493, 0.648] |
| detector | 0.884 [0.873, 0.894] | 0.302 [0.272, 0.331] | 0.904 [0.861, 0.947] | 0.709 [0.594, 0.812] | 0.745 [0.708, 0.780] |
| detector_seed1 | 0.886 [0.876, 0.895] | 0.303 [0.274, 0.333] | 0.915 [0.873, 0.957] | 0.747 [0.644, 0.836] | 0.736 [0.687, 0.782] |
| detector_seed2 | 0.888 [0.878, 0.897] | 0.305 [0.277, 0.335] | 0.907 [0.859, 0.955] | 0.727 [0.632, 0.824] | 0.766 [0.724, 0.811] |
| unet | 0.884 [0.873, 0.895] | 0.302 [0.274, 0.332] | 0.927 [0.885, 0.965] | 0.752 [0.640, 0.850] | 0.854 [0.819, 0.883] |
| unet_seed1 | 0.886 [0.874, 0.897] | 0.304 [0.276, 0.333] | 0.926 [0.886, 0.965] | 0.727 [0.641, 0.806] | 0.859 [0.818, 0.895] |
| unet_seed2 | 0.886 [0.873, 0.898] | 0.303 [0.275, 0.333] | 0.943 [0.903, 0.983] | 0.753 [0.663, 0.840] | 0.856 [0.827, 0.884] |
| detector_b100 | 0.864 [0.853, 0.875] | 0.282 [0.253, 0.310] | 0.842 [0.799, 0.888] | 0.630 [0.528, 0.725] | 0.715 [0.674, 0.755] |

## la

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.445 [0.402, 0.488] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.452 [0.409, 0.495] | 0.007 [-0.006, 0.020] | - | - | - |
| zeroshot | 0.000 [0.000, 0.000] | -0.445 [-0.488, -0.402] | not interpretable | not interpretable | - |
| vlm_a_ep3 | 0.704 [0.674, 0.729] | 0.259 [0.220, 0.296] | 0.731 [0.620, 0.861] | 0.494 [0.271, 0.706] | 0.546 [0.333, 0.726] |
| vlm_a_ep6 | 0.716 [0.689, 0.741] | 0.271 [0.233, 0.307] | 0.705 [0.579, 0.835] | 0.480 [0.241, 0.711] | 0.708 [0.550, 0.854] |
| vlm_a_seed1_ep3 | 0.710 [0.684, 0.734] | 0.264 [0.227, 0.301] | 0.689 [0.534, 0.837] | 0.499 [0.224, 0.753] | 0.637 [0.465, 0.797] |
| vlm_a_seed1_ep6 | 0.712 [0.684, 0.737] | 0.267 [0.229, 0.305] | 0.765 [0.629, 0.900] | 0.589 [0.344, 0.820] | 0.609 [0.397, 0.804] |
| vlm_a_vt_ep3 | 0.828 [0.811, 0.844] | 0.383 [0.340, 0.425] | 0.828 [0.750, 0.907] | 0.662 [0.535, 0.770] | 0.797 [0.716, 0.874] |
| vlm_a_vt_ep6 | 0.841 [0.825, 0.856] | 0.396 [0.354, 0.438] | 0.845 [0.772, 0.920] | 0.702 [0.565, 0.816] | 0.791 [0.717, 0.864] |
| vlm_a_vt_seed1_ep3 | 0.824 [0.803, 0.843] | 0.379 [0.336, 0.421] | 0.808 [0.733, 0.883] | 0.651 [0.516, 0.767] | 0.835 [0.771, 0.900] |
| vlm_a_vt_seed1_ep6 | 0.838 [0.824, 0.853] | 0.393 [0.353, 0.433] | 0.859 [0.790, 0.929] | 0.700 [0.566, 0.810] | 0.815 [0.740, 0.893] |
| vlm_b_ep3 | 0.607 [0.578, 0.636] | 0.162 [0.128, 0.198] | 0.426 [0.246, 0.597] | -0.003 [-0.314, 0.297] | 0.484 [0.320, 0.631] |
| vlm_b_ep6 | 0.597 [0.568, 0.624] | 0.152 [0.116, 0.188] | 0.403 [0.227, 0.582] | 0.005 [-0.263, 0.281] | 0.417 [0.246, 0.579] |
| vlm_c_ep3 | 0.702 [0.674, 0.726] | 0.257 [0.222, 0.292] | 0.701 [0.574, 0.833] | 0.435 [0.206, 0.669] | 0.615 [0.487, 0.745] |
| vlm_c_ep6 | 0.738 [0.713, 0.760] | 0.293 [0.255, 0.331] | 0.718 [0.601, 0.839] | 0.520 [0.325, 0.696] | 0.675 [0.555, 0.794] |
| detector | 0.846 [0.832, 0.860] | 0.401 [0.361, 0.438] | 0.896 [0.795, 1.013] | 0.765 [0.643, 0.893] | 0.787 [0.711, 0.852] |
| detector_seed1 | 0.844 [0.828, 0.859] | 0.399 [0.358, 0.437] | 0.900 [0.804, 1.013] | 0.746 [0.615, 0.876] | 0.876 [0.835, 0.919] |
| detector_seed2 | 0.844 [0.826, 0.861] | 0.399 [0.358, 0.437] | 0.890 [0.772, 1.036] | 0.705 [0.543, 0.854] | 0.850 [0.808, 0.891] |
| unet | 0.846 [0.826, 0.864] | 0.401 [0.358, 0.440] | 0.898 [0.847, 0.946] | 0.782 [0.668, 0.881] | 0.925 [0.893, 0.957] |
| unet_seed1 | 0.844 [0.822, 0.861] | 0.398 [0.356, 0.437] | 0.884 [0.791, 0.955] | 0.748 [0.552, 0.904] | 0.910 [0.863, 0.951] |
| unet_seed2 | 0.839 [0.813, 0.860] | 0.394 [0.351, 0.434] | 0.856 [0.771, 0.929] | 0.699 [0.541, 0.840] | 0.932 [0.877, 0.973] |
| detector_b100 | 0.832 [0.813, 0.848] | 0.386 [0.347, 0.425] | 0.854 [0.746, 0.983] | 0.697 [0.577, 0.822] | 0.791 [0.673, 0.875] |

## wall_l

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.307 [0.267, 0.349] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.321 [0.278, 0.365] | 0.014 [-0.006, 0.033] | - | - | - |
| zeroshot | 0.001 [0.000, 0.002] | -0.306 [-0.349, -0.265] | not interpretable | not interpretable | - |
| vlm_a_ep3 | 0.567 [0.540, 0.596] | 0.260 [0.217, 0.303] | 0.861 [0.732, 0.997] | 0.561 [0.393, 0.726] | - |
| vlm_a_ep6 | 0.577 [0.552, 0.604] | 0.270 [0.230, 0.309] | 0.850 [0.721, 0.988] | 0.587 [0.451, 0.741] | - |
| vlm_a_seed1_ep3 | 0.580 [0.552, 0.609] | 0.273 [0.231, 0.314] | 0.893 [0.773, 1.026] | 0.630 [0.468, 0.797] | - |
| vlm_a_seed1_ep6 | 0.591 [0.564, 0.618] | 0.284 [0.243, 0.323] | 0.880 [0.757, 1.006] | 0.663 [0.540, 0.806] | - |
| vlm_a_vt_ep3 | 0.730 [0.710, 0.748] | 0.422 [0.382, 0.462] | 0.869 [0.803, 0.939] | 0.693 [0.583, 0.796] | - |
| vlm_a_vt_ep6 | 0.740 [0.721, 0.758] | 0.432 [0.390, 0.473] | 0.874 [0.814, 0.937] | 0.702 [0.604, 0.781] | - |
| vlm_a_vt_seed1_ep3 | 0.729 [0.711, 0.746] | 0.422 [0.383, 0.459] | 0.844 [0.780, 0.907] | 0.661 [0.553, 0.756] | - |
| vlm_a_vt_seed1_ep6 | 0.742 [0.722, 0.760] | 0.435 [0.392, 0.476] | 0.874 [0.812, 0.936] | 0.732 [0.647, 0.805] | - |
| vlm_b_ep3 | 0.480 [0.448, 0.513] | 0.173 [0.133, 0.216] | 0.559 [0.433, 0.690] | 0.510 [0.331, 0.694] | - |
| vlm_b_ep6 | 0.455 [0.425, 0.486] | 0.148 [0.110, 0.186] | 0.520 [0.349, 0.703] | 0.393 [0.154, 0.657] | - |
| vlm_c_ep3 | 0.576 [0.551, 0.604] | 0.268 [0.228, 0.310] | 0.824 [0.710, 0.944] | 0.526 [0.361, 0.674] | - |
| vlm_c_ep6 | 0.585 [0.560, 0.611] | 0.278 [0.240, 0.316] | 0.853 [0.735, 0.975] | 0.608 [0.469, 0.739] | - |
| detector | 0.768 [0.753, 0.784] | 0.461 [0.420, 0.500] | 0.900 [0.828, 0.964] | 0.758 [0.654, 0.848] | - |
| detector_seed1 | 0.756 [0.739, 0.773] | 0.449 [0.408, 0.487] | 0.885 [0.813, 0.953] | 0.727 [0.626, 0.813] | - |
| detector_seed2 | 0.757 [0.736, 0.777] | 0.450 [0.408, 0.490] | 0.948 [0.855, 1.034] | 0.844 [0.657, 1.052] | - |
| unet | 0.775 [0.758, 0.791] | 0.467 [0.427, 0.505] | 0.941 [0.868, 1.010] | 0.824 [0.702, 0.925] | - |
| unet_seed1 | 0.771 [0.750, 0.790] | 0.464 [0.424, 0.502] | 0.915 [0.816, 0.999] | 0.729 [0.536, 0.866] | - |
| unet_seed2 | 0.782 [0.766, 0.798] | 0.474 [0.434, 0.512] | 0.925 [0.870, 0.973] | 0.778 [0.692, 0.850] | - |
| detector_b100 | 0.726 [0.703, 0.749] | 0.419 [0.379, 0.457] | 0.839 [0.760, 0.918] | 0.555 [0.181, 0.774] | - |

## wall_r

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.316 [0.273, 0.362] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.310 [0.269, 0.354] | -0.006 [-0.012, -0.001] | - | - | - |
| zeroshot | 0.002 [0.000, 0.005] | -0.314 [-0.360, -0.271] | not interpretable | not interpretable | - |
| vlm_a_ep3 | 0.539 [0.513, 0.564] | 0.222 [0.180, 0.264] | 0.621 [0.507, 0.735] | 0.522 [0.317, 0.719] | - |
| vlm_a_ep6 | 0.562 [0.535, 0.588] | 0.246 [0.204, 0.287] | 0.634 [0.529, 0.739] | 0.555 [0.349, 0.740] | - |
| vlm_a_seed1_ep3 | 0.542 [0.517, 0.567] | 0.226 [0.181, 0.268] | 0.656 [0.524, 0.785] | 0.535 [0.351, 0.714] | - |
| vlm_a_seed1_ep6 | 0.562 [0.531, 0.591] | 0.246 [0.204, 0.286] | 0.629 [0.502, 0.745] | 0.531 [0.317, 0.738] | - |
| vlm_a_vt_ep3 | 0.685 [0.665, 0.705] | 0.369 [0.325, 0.412] | 0.801 [0.712, 0.888] | 0.697 [0.548, 0.838] | - |
| vlm_a_vt_ep6 | 0.696 [0.675, 0.716] | 0.380 [0.337, 0.421] | 0.800 [0.685, 0.897] | 0.665 [0.440, 0.863] | - |
| vlm_a_vt_seed1_ep3 | 0.691 [0.673, 0.711] | 0.375 [0.332, 0.417] | 0.819 [0.738, 0.901] | 0.711 [0.576, 0.844] | - |
| vlm_a_vt_seed1_ep6 | 0.702 [0.684, 0.720] | 0.386 [0.339, 0.429] | 0.863 [0.775, 0.948] | 0.730 [0.594, 0.876] | - |
| vlm_b_ep3 | 0.455 [0.419, 0.491] | 0.139 [0.103, 0.176] | 0.392 [0.266, 0.527] | 0.274 [0.073, 0.500] | - |
| vlm_b_ep6 | 0.459 [0.425, 0.494] | 0.143 [0.110, 0.178] | 0.415 [0.286, 0.537] | 0.282 [0.066, 0.529] | - |
| vlm_c_ep3 | 0.528 [0.499, 0.556] | 0.211 [0.170, 0.254] | 0.555 [0.444, 0.665] | 0.424 [0.247, 0.631] | - |
| vlm_c_ep6 | 0.546 [0.518, 0.574] | 0.229 [0.193, 0.268] | 0.609 [0.496, 0.708] | 0.459 [0.269, 0.636] | - |
| detector | 0.693 [0.671, 0.715] | 0.377 [0.334, 0.418] | 0.813 [0.743, 0.891] | 0.674 [0.530, 0.823] | - |
| detector_seed1 | 0.703 [0.681, 0.724] | 0.386 [0.346, 0.426] | 0.849 [0.759, 0.927] | 0.718 [0.546, 0.876] | - |
| detector_seed2 | 0.695 [0.673, 0.716] | 0.379 [0.336, 0.422] | 0.829 [0.746, 0.912] | 0.735 [0.575, 0.894] | - |
| unet | 0.714 [0.684, 0.742] | 0.398 [0.351, 0.444] | 0.869 [0.810, 0.931] | 0.833 [0.727, 0.944] | - |
| unet_seed1 | 0.716 [0.685, 0.744] | 0.400 [0.361, 0.439] | 0.767 [0.626, 0.874] | 0.624 [0.382, 0.823] | - |
| unet_seed2 | 0.716 [0.684, 0.744] | 0.399 [0.361, 0.439] | 0.861 [0.804, 0.914] | 0.797 [0.687, 0.891] | - |
| detector_b100 | 0.647 [0.616, 0.677] | 0.331 [0.290, 0.373] | 0.712 [0.638, 0.799] | 0.615 [0.474, 0.776] | - |

## Box-derived contraction (LV)

| arm | area change, ratio of means to truth | Spearman with truth | bottom-edge excursion MAE (mm) |
|---|---|---|---|
| prior | 0.000 [0.000, 0.000] | - | 7.78 [7.05, 8.46] |
| zeroshot | not interpretable | not interpretable | not interpretable |
| vlm_a_ep3 | 0.811 [0.696, 0.926] | 0.427 [0.243, 0.581] | 3.88 [2.94, 4.91] |
| vlm_a_ep6 | 0.859 [0.745, 0.972] | 0.433 [0.213, 0.612] | 3.99 [3.19, 4.92] |
| vlm_a_seed1_ep3 | 0.814 [0.699, 0.926] | 0.456 [0.265, 0.633] | 3.80 [2.95, 4.67] |
| vlm_a_seed1_ep6 | 0.825 [0.724, 0.925] | 0.543 [0.374, 0.677] | 3.24 [2.55, 3.97] |
| vlm_a_vt_ep3 | 0.917 [0.862, 0.971] | 0.721 [0.569, 0.824] | 1.84 [1.41, 2.34] |
| vlm_a_vt_ep6 | 0.947 [0.896, 0.999] | 0.759 [0.617, 0.851] | 1.84 [1.43, 2.27] |
| vlm_a_vt_seed1_ep3 | 0.938 [0.890, 0.990] | 0.772 [0.637, 0.862] | 1.76 [1.40, 2.15] |
| vlm_a_vt_seed1_ep6 | 0.947 [0.897, 1.000] | 0.754 [0.629, 0.841] | 1.54 [1.12, 2.01] |
| vlm_b_ep3 | 0.533 [0.421, 0.648] | 0.257 [0.036, 0.444] | 5.15 [4.10, 6.33] |
| vlm_b_ep6 | 0.515 [0.397, 0.632] | 0.218 [-0.001, 0.411] | 5.38 [4.42, 6.33] |
| vlm_c_ep3 | 0.769 [0.676, 0.860] | 0.435 [0.253, 0.596] | 3.71 [2.97, 4.54] |
| vlm_c_ep6 | 0.776 [0.683, 0.866] | 0.444 [0.248, 0.617] | 3.38 [2.61, 4.23] |
| detector | 0.960 [0.911, 1.010] | 0.710 [0.554, 0.817] | 1.85 [1.40, 2.33] |
| detector_seed1 | 0.971 [0.923, 1.019] | 0.718 [0.575, 0.819] | 1.79 [1.30, 2.39] |
| detector_seed2 | 0.963 [0.911, 1.011] | 0.756 [0.601, 0.858] | 1.67 [1.18, 2.26] |
| unet | 0.985 [0.949, 1.021] | 0.805 [0.677, 0.884] | 1.38 [1.04, 1.75] |
| unet_seed1 | 0.979 [0.941, 1.016] | 0.790 [0.661, 0.875] | 1.39 [1.08, 1.74] |
| unet_seed2 | 0.981 [0.935, 1.022] | 0.801 [0.677, 0.882] | 1.32 [1.05, 1.64] |
| detector_b100 | 0.882 [0.834, 0.932] | 0.685 [0.537, 0.789] | 1.98 [1.49, 2.56] |

## Precondition L and primary endpoints

Precondition L (vlm_a_ep6 minus prior, LV mean IoU): 0.206 [0.180, 0.232] -> holds.
LA (reported, not a condition): 0.271 [0.233, 0.307].

P1: U-Net - VLM-A (main) (R_sys centered, LV): 0.102 [-0.039, 0.232]
P2: detector - VLM-A (main) (R_sys centered, LV): 0.060 [-0.088, 0.202]
P1 leaving out one patient: 0.077 (without patient0273) to 0.128 (without patient0242)
P2 leaving out one patient: 0.033 (without patient0223) to 0.086 (without patient0052)

## Contrasts (A minus B)

| contrast | struct | metric | difference |
|---|---|---|---|
| unet-vlm_a_ep6 | lv | mean_iou | 0.096 [0.081, 0.110] |
| unet-vlm_a_ep6 | lv | r_sys_uncentered | 0.037 [-0.064, 0.137] |
| unet-vlm_a_ep6 | lv | r_sys_centered | 0.102 [-0.039, 0.232] |
| unet-vlm_a_ep6 | lv | r_warp_110 | 0.281 [0.164, 0.392] |
| unet-vlm_a_ep6 | lv | r_warp_090 | 0.432 [0.320, 0.546] |
| unet-vlm_a_ep6 | la | mean_iou | 0.130 [0.110, 0.152] |
| unet-vlm_a_ep6 | la | r_sys_uncentered | 0.192 [0.048, 0.341] |
| unet-vlm_a_ep6 | la | r_sys_centered | 0.302 [0.050, 0.561] |
| unet-vlm_a_ep6 | la | r_warp_110 | 0.217 [0.072, 0.374] |
| unet-vlm_a_ep6 | la | r_warp_090 | 0.384 [0.226, 0.535] |
| unet-vlm_a_ep6 | wall_l | mean_iou | 0.197 [0.171, 0.224] |
| unet-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.091 [-0.077, 0.260] |
| unet-vlm_a_ep6 | wall_l | r_sys_centered | 0.238 [0.021, 0.443] |
| unet-vlm_a_ep6 | wall_r | mean_iou | 0.152 [0.119, 0.184] |
| unet-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.235 [0.103, 0.372] |
| unet-vlm_a_ep6 | wall_r | r_sys_centered | 0.278 [0.082, 0.491] |
| detector-vlm_a_ep6 | lv | mean_iou | 0.096 [0.082, 0.108] |
| detector-vlm_a_ep6 | lv | r_sys_uncentered | 0.014 [-0.094, 0.115] |
| detector-vlm_a_ep6 | lv | r_sys_centered | 0.060 [-0.088, 0.202] |
| detector-vlm_a_ep6 | lv | r_warp_110 | 0.172 [0.054, 0.284] |
| detector-vlm_a_ep6 | lv | r_warp_090 | 0.385 [0.277, 0.496] |
| detector-vlm_a_ep6 | la | mean_iou | 0.130 [0.110, 0.151] |
| detector-vlm_a_ep6 | la | r_sys_uncentered | 0.191 [0.059, 0.319] |
| detector-vlm_a_ep6 | la | r_sys_centered | 0.284 [0.072, 0.513] |
| detector-vlm_a_ep6 | la | r_warp_110 | 0.079 [-0.086, 0.262] |
| detector-vlm_a_ep6 | la | r_warp_090 | 0.390 [0.222, 0.552] |
| detector-vlm_a_ep6 | wall_l | mean_iou | 0.191 [0.164, 0.217] |
| detector-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.050 [-0.114, 0.212] |
| detector-vlm_a_ep6 | wall_l | r_sys_centered | 0.171 [-0.030, 0.361] |
| detector-vlm_a_ep6 | wall_r | mean_iou | 0.131 [0.106, 0.155] |
| detector-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.180 [0.041, 0.314] |
| detector-vlm_a_ep6 | wall_r | r_sys_centered | 0.120 [-0.107, 0.365] |
| unet-detector | lv | mean_iou | 0.000 [-0.006, 0.008] |
| unet-detector | lv | r_sys_uncentered | 0.023 [-0.010, 0.057] |
| unet-detector | lv | r_sys_centered | 0.042 [-0.030, 0.111] |
| unet-detector | lv | r_warp_110 | 0.109 [0.057, 0.159] |
| unet-detector | lv | r_warp_090 | 0.046 [0.011, 0.082] |
| unet-detector | la | mean_iou | -0.000 [-0.014, 0.014] |
| unet-detector | la | r_sys_uncentered | 0.001 [-0.131, 0.118] |
| unet-detector | la | r_sys_centered | 0.018 [-0.112, 0.142] |
| unet-detector | la | r_warp_110 | 0.139 [0.070, 0.217] |
| unet-detector | la | r_warp_090 | -0.005 [-0.073, 0.054] |
| unet-detector | wall_l | mean_iou | 0.006 [-0.009, 0.021] |
| unet-detector | wall_l | r_sys_uncentered | 0.041 [-0.025, 0.109] |
| unet-detector | wall_l | r_sys_centered | 0.066 [-0.022, 0.147] |
| unet-detector | wall_r | mean_iou | 0.021 [-0.000, 0.042] |
| unet-detector | wall_r | r_sys_uncentered | 0.055 [-0.016, 0.118] |
| unet-detector | wall_r | r_sys_centered | 0.159 [0.049, 0.247] |
| vlm_a_ep6-vlm_a_ep3 | lv | mean_iou | 0.002 [-0.006, 0.009] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_sys_uncentered | 0.053 [-0.005, 0.113] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_sys_centered | 0.041 [-0.030, 0.113] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_warp_110 | -0.032 [-0.110, 0.048] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_warp_090 | 0.069 [-0.007, 0.150] |
| vlm_a_ep6-vlm_a_ep3 | la | mean_iou | 0.012 [0.002, 0.023] |
| vlm_a_ep6-vlm_a_ep3 | la | r_sys_uncentered | -0.026 [-0.110, 0.060] |
| vlm_a_ep6-vlm_a_ep3 | la | r_sys_centered | -0.014 [-0.163, 0.164] |
| vlm_a_ep6-vlm_a_ep3 | la | r_warp_110 | 0.161 [-0.008, 0.368] |
| vlm_a_ep6-vlm_a_ep3 | la | r_warp_090 | -0.095 [-0.209, 0.032] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | mean_iou | 0.010 [-0.002, 0.022] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | r_sys_uncentered | -0.011 [-0.079, 0.056] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | r_sys_centered | 0.026 [-0.066, 0.136] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | mean_iou | 0.023 [0.007, 0.039] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.013 [-0.054, 0.086] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | r_sys_centered | 0.033 [-0.090, 0.152] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | mean_iou | 0.085 [0.072, 0.096] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_sys_uncentered | 0.013 [-0.082, 0.098] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_sys_centered | 0.083 [-0.048, 0.212] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_warp_110 | 0.133 [0.011, 0.256] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_warp_090 | 0.158 [0.051, 0.275] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | mean_iou | 0.125 [0.103, 0.148] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_sys_uncentered | 0.140 [-0.012, 0.298] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_sys_centered | 0.222 [-0.013, 0.456] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_warp_110 | 0.083 [-0.071, 0.249] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_warp_090 | 0.181 [0.019, 0.337] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | mean_iou | 0.163 [0.138, 0.188] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.023 [-0.116, 0.166] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | r_sys_centered | 0.116 [-0.075, 0.286] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | mean_iou | 0.134 [0.111, 0.157] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.167 [-0.008, 0.316] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | r_sys_centered | 0.110 [-0.208, 0.422] |
| unet-vlm_a_vt_ep6 | lv | mean_iou | 0.011 [0.003, 0.019] |
| unet-vlm_a_vt_ep6 | lv | r_sys_uncentered | 0.024 [-0.012, 0.057] |
| unet-vlm_a_vt_ep6 | lv | r_sys_centered | 0.019 [-0.048, 0.080] |
| unet-vlm_a_vt_ep6 | lv | r_warp_110 | 0.147 [0.088, 0.205] |
| unet-vlm_a_vt_ep6 | lv | r_warp_090 | 0.273 [0.208, 0.336] |
| unet-vlm_a_vt_ep6 | la | mean_iou | 0.005 [-0.010, 0.019] |
| unet-vlm_a_vt_ep6 | la | r_sys_uncentered | 0.052 [-0.009, 0.114] |
| unet-vlm_a_vt_ep6 | la | r_sys_centered | 0.080 [-0.035, 0.201] |
| unet-vlm_a_vt_ep6 | la | r_warp_110 | 0.134 [0.055, 0.212] |
| unet-vlm_a_vt_ep6 | la | r_warp_090 | 0.203 [0.112, 0.302] |
| unet-vlm_a_vt_ep6 | wall_l | mean_iou | 0.035 [0.017, 0.053] |
| unet-vlm_a_vt_ep6 | wall_l | r_sys_uncentered | 0.067 [-0.017, 0.145] |
| unet-vlm_a_vt_ep6 | wall_l | r_sys_centered | 0.122 [0.016, 0.226] |
| unet-vlm_a_vt_ep6 | wall_r | mean_iou | 0.018 [-0.007, 0.042] |
| unet-vlm_a_vt_ep6 | wall_r | r_sys_uncentered | 0.069 [-0.038, 0.187] |
| unet-vlm_a_vt_ep6 | wall_r | r_sys_centered | 0.169 [-0.016, 0.363] |
| detector-vlm_a_vt_ep6 | lv | mean_iou | 0.011 [0.004, 0.018] |
| detector-vlm_a_vt_ep6 | lv | r_sys_uncentered | 0.001 [-0.039, 0.039] |
| detector-vlm_a_vt_ep6 | lv | r_sys_centered | -0.023 [-0.102, 0.047] |
| detector-vlm_a_vt_ep6 | lv | r_warp_110 | 0.038 [-0.011, 0.089] |
| detector-vlm_a_vt_ep6 | lv | r_warp_090 | 0.227 [0.154, 0.298] |
| detector-vlm_a_vt_ep6 | la | mean_iou | 0.005 [-0.008, 0.018] |
| detector-vlm_a_vt_ep6 | la | r_sys_uncentered | 0.051 [-0.091, 0.200] |
| detector-vlm_a_vt_ep6 | la | r_sys_centered | 0.062 [-0.084, 0.229] |
| detector-vlm_a_vt_ep6 | la | r_warp_110 | -0.005 [-0.091, 0.079] |
| detector-vlm_a_vt_ep6 | la | r_warp_090 | 0.209 [0.112, 0.318] |
| detector-vlm_a_vt_ep6 | wall_l | mean_iou | 0.029 [0.014, 0.045] |
| detector-vlm_a_vt_ep6 | wall_l | r_sys_uncentered | 0.026 [-0.039, 0.085] |
| detector-vlm_a_vt_ep6 | wall_l | r_sys_centered | 0.056 [-0.022, 0.129] |
| detector-vlm_a_vt_ep6 | wall_r | mean_iou | -0.003 [-0.022, 0.017] |
| detector-vlm_a_vt_ep6 | wall_r | r_sys_uncentered | 0.013 [-0.068, 0.100] |
| detector-vlm_a_vt_ep6 | wall_r | r_sys_centered | 0.010 [-0.159, 0.180] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | mean_iou | 0.084 [0.072, 0.096] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_sys_uncentered | 0.005 [-0.090, 0.095] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_sys_centered | 0.083 [-0.054, 0.219] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_warp_110 | 0.101 [-0.035, 0.232] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_warp_090 | 0.210 [0.097, 0.322] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | mean_iou | 0.122 [0.101, 0.146] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_sys_uncentered | 0.154 [0.021, 0.285] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_sys_centered | 0.220 [-0.017, 0.462] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_warp_110 | 0.108 [-0.047, 0.272] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_warp_090 | 0.212 [0.042, 0.378] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | mean_iou | 0.165 [0.138, 0.193] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.023 [-0.109, 0.156] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | r_sys_centered | 0.145 [-0.012, 0.283] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | mean_iou | 0.140 [0.112, 0.168] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.230 [0.074, 0.373] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | r_sys_centered | 0.176 [-0.073, 0.444] |
| unet-vlm_a_seed1_ep6 | lv | mean_iou | 0.087 [0.073, 0.101] |
| unet-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.079 [-0.009, 0.162] |
| unet-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.093 [-0.023, 0.202] |
| unet-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.193 [0.086, 0.294] |
| unet-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.461 [0.362, 0.558] |
| unet-vlm_a_seed1_ep6 | la | mean_iou | 0.134 [0.111, 0.158] |
| unet-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.133 [-0.014, 0.282] |
| unet-vlm_a_seed1_ep6 | la | r_sys_centered | 0.194 [-0.053, 0.460] |
| unet-vlm_a_seed1_ep6 | la | r_warp_110 | 0.316 [0.120, 0.526] |
| unet-vlm_a_seed1_ep6 | la | r_warp_090 | 0.349 [0.191, 0.507] |
| unet-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.183 [0.159, 0.209] |
| unet-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.060 [-0.090, 0.217] |
| unet-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.161 [-0.027, 0.334] |
| unet-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.152 [0.121, 0.186] |
| unet-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.240 [0.111, 0.386] |
| unet-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.302 [0.077, 0.531] |
| detector-vlm_a_seed1_ep6 | lv | mean_iou | 0.086 [0.073, 0.099] |
| detector-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.056 [-0.038, 0.145] |
| detector-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.050 [-0.082, 0.179] |
| detector-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.084 [-0.007, 0.171] |
| detector-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.414 [0.309, 0.515] |
| detector-vlm_a_seed1_ep6 | la | mean_iou | 0.134 [0.113, 0.156] |
| detector-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.131 [-0.001, 0.264] |
| detector-vlm_a_seed1_ep6 | la | r_sys_centered | 0.176 [-0.005, 0.363] |
| detector-vlm_a_seed1_ep6 | la | r_warp_110 | 0.178 [-0.032, 0.406] |
| detector-vlm_a_seed1_ep6 | la | r_warp_090 | 0.354 [0.197, 0.507] |
| detector-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.177 [0.152, 0.203] |
| detector-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.019 [-0.124, 0.160] |
| detector-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.095 [-0.068, 0.255] |
| detector-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.131 [0.108, 0.155] |
| detector-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.185 [0.050, 0.323] |
| detector-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.144 [-0.092, 0.400] |
| unet_seed1-vlm_a_seed1_ep6 | lv | mean_iou | 0.088 [0.075, 0.102] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.077 [-0.011, 0.159] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.068 [-0.058, 0.185] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.198 [0.105, 0.296] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.482 [0.382, 0.584] |
| unet_seed1-vlm_a_seed1_ep6 | la | mean_iou | 0.131 [0.106, 0.157] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.119 [-0.046, 0.279] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_sys_centered | 0.160 [-0.139, 0.437] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_warp_110 | 0.301 [0.098, 0.524] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_warp_090 | 0.342 [0.175, 0.510] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.180 [0.156, 0.204] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.034 [-0.147, 0.197] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.066 [-0.166, 0.259] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.155 [0.127, 0.184] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.139 [-0.037, 0.308] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.093 [-0.214, 0.403] |
| detector_seed1-vlm_a_seed1_ep6 | lv | mean_iou | 0.088 [0.074, 0.101] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.067 [-0.027, 0.155] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.088 [-0.034, 0.202] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.075 [-0.013, 0.163] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.445 [0.341, 0.544] |
| detector_seed1-vlm_a_seed1_ep6 | la | mean_iou | 0.132 [0.111, 0.154] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.135 [-0.002, 0.272] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_sys_centered | 0.157 [-0.027, 0.346] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_warp_110 | 0.268 [0.073, 0.480] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_warp_090 | 0.341 [0.183, 0.499] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.165 [0.142, 0.190] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.005 [-0.129, 0.138] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.063 [-0.085, 0.209] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.141 [0.116, 0.166] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.220 [0.074, 0.366] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.187 [-0.071, 0.447] |
| unet-vlm_a_ep3 | lv | mean_iou | 0.098 [0.082, 0.114] |
| unet-vlm_a_ep3 | lv | r_sys_uncentered | 0.090 [-0.014, 0.187] |
| unet-vlm_a_ep3 | lv | r_sys_centered | 0.144 [0.012, 0.266] |
| unet-vlm_a_ep3 | lv | r_warp_110 | 0.249 [0.136, 0.347] |
| unet-vlm_a_ep3 | lv | r_warp_090 | 0.500 [0.396, 0.609] |
| unet-vlm_a_ep3 | la | mean_iou | 0.142 [0.120, 0.166] |
| unet-vlm_a_ep3 | la | r_sys_uncentered | 0.166 [0.023, 0.297] |
| unet-vlm_a_ep3 | la | r_sys_centered | 0.288 [0.044, 0.536] |
| unet-vlm_a_ep3 | la | r_warp_110 | 0.379 [0.197, 0.589] |
| unet-vlm_a_ep3 | la | r_warp_090 | 0.290 [0.158, 0.416] |
| unet-vlm_a_ep3 | wall_l | mean_iou | 0.207 [0.179, 0.236] |
| unet-vlm_a_ep3 | wall_l | r_sys_uncentered | 0.080 [-0.068, 0.240] |
| unet-vlm_a_ep3 | wall_l | r_sys_centered | 0.263 [0.050, 0.478] |
| unet-vlm_a_ep3 | wall_r | mean_iou | 0.175 [0.142, 0.208] |
| unet-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.248 [0.117, 0.382] |
| unet-vlm_a_ep3 | wall_r | r_sys_centered | 0.311 [0.106, 0.523] |
| detector-vlm_a_ep3 | lv | mean_iou | 0.097 [0.084, 0.112] |
| detector-vlm_a_ep3 | lv | r_sys_uncentered | 0.068 [-0.040, 0.170] |
| detector-vlm_a_ep3 | lv | r_sys_centered | 0.101 [-0.036, 0.222] |
| detector-vlm_a_ep3 | lv | r_warp_110 | 0.140 [0.040, 0.227] |
| detector-vlm_a_ep3 | lv | r_warp_090 | 0.454 [0.350, 0.558] |
| detector-vlm_a_ep3 | la | mean_iou | 0.142 [0.121, 0.166] |
| detector-vlm_a_ep3 | la | r_sys_uncentered | 0.165 [0.029, 0.293] |
| detector-vlm_a_ep3 | la | r_sys_centered | 0.270 [0.066, 0.483] |
| detector-vlm_a_ep3 | la | r_warp_110 | 0.240 [0.034, 0.464] |
| detector-vlm_a_ep3 | la | r_warp_090 | 0.295 [0.141, 0.434] |
| detector-vlm_a_ep3 | wall_l | mean_iou | 0.201 [0.173, 0.228] |
| detector-vlm_a_ep3 | wall_l | r_sys_uncentered | 0.039 [-0.106, 0.187] |
| detector-vlm_a_ep3 | wall_l | r_sys_centered | 0.197 [0.000, 0.406] |
| detector-vlm_a_ep3 | wall_r | mean_iou | 0.154 [0.129, 0.179] |
| detector-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.193 [0.053, 0.329] |
| detector-vlm_a_ep3 | wall_r | r_sys_centered | 0.153 [-0.076, 0.403] |
| vlm_c_ep6-vlm_b_ep6 | lv | mean_iou | 0.077 [0.061, 0.094] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_sys_uncentered | 0.230 [0.128, 0.326] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_sys_centered | 0.132 [-0.016, 0.271] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_warp_110 | 0.256 [0.118, 0.390] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_warp_090 | 0.160 [-0.009, 0.348] |
| vlm_c_ep6-vlm_b_ep6 | la | mean_iou | 0.141 [0.122, 0.162] |
| vlm_c_ep6-vlm_b_ep6 | la | r_sys_uncentered | 0.315 [0.172, 0.458] |
| vlm_c_ep6-vlm_b_ep6 | la | r_sys_centered | 0.514 [0.264, 0.734] |
| vlm_c_ep6-vlm_b_ep6 | la | r_warp_110 | 0.258 [0.084, 0.430] |
| vlm_c_ep6-vlm_b_ep6 | la | r_warp_090 | -0.067 [-0.248, 0.106] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | mean_iou | 0.130 [0.109, 0.152] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | r_sys_uncentered | 0.332 [0.205, 0.465] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | r_sys_centered | 0.216 [-0.023, 0.409] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | mean_iou | 0.086 [0.060, 0.112] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | r_sys_uncentered | 0.194 [0.076, 0.302] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | r_sys_centered | 0.177 [-0.051, 0.377] |
| vlm_a_ep6-vlm_c_ep6 | lv | mean_iou | -0.002 [-0.012, 0.007] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_sys_uncentered | 0.102 [0.031, 0.173] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_sys_centered | 0.123 [-0.005, 0.263] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_warp_110 | 0.007 [-0.087, 0.098] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_warp_090 | -0.125 [-0.213, -0.045] |
| vlm_a_ep6-vlm_c_ep6 | la | mean_iou | -0.022 [-0.038, -0.006] |
| vlm_a_ep6-vlm_c_ep6 | la | r_sys_uncentered | -0.013 [-0.090, 0.066] |
| vlm_a_ep6-vlm_c_ep6 | la | r_sys_centered | -0.040 [-0.206, 0.155] |
| vlm_a_ep6-vlm_c_ep6 | la | r_warp_110 | 0.033 [-0.101, 0.162] |
| vlm_a_ep6-vlm_c_ep6 | la | r_warp_090 | -0.041 [-0.176, 0.109] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | mean_iou | -0.008 [-0.021, 0.005] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | r_sys_uncentered | -0.002 [-0.085, 0.085] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | r_sys_centered | -0.022 [-0.138, 0.135] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | mean_iou | 0.016 [0.001, 0.032] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | r_sys_uncentered | 0.024 [-0.070, 0.118] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | r_sys_centered | 0.096 [-0.047, 0.226] |
| unet_seed1-vlm_a_ep6 | lv | mean_iou | 0.098 [0.083, 0.111] |
| unet_seed1-vlm_a_ep6 | lv | r_sys_uncentered | 0.036 [-0.065, 0.134] |
| unet_seed1-vlm_a_ep6 | lv | r_sys_centered | 0.077 [-0.070, 0.223] |
| unet_seed1-vlm_a_ep6 | lv | r_warp_110 | 0.286 [0.174, 0.403] |
| unet_seed1-vlm_a_ep6 | lv | r_warp_090 | 0.453 [0.340, 0.575] |
| unet_seed1-vlm_a_ep6 | la | mean_iou | 0.128 [0.108, 0.149] |
| unet_seed1-vlm_a_ep6 | la | r_sys_uncentered | 0.178 [0.016, 0.325] |
| unet_seed1-vlm_a_ep6 | la | r_sys_centered | 0.268 [-0.020, 0.535] |
| unet_seed1-vlm_a_ep6 | la | r_warp_110 | 0.202 [0.041, 0.376] |
| unet_seed1-vlm_a_ep6 | la | r_warp_090 | 0.378 [0.206, 0.538] |
| unet_seed1-vlm_a_ep6 | wall_l | mean_iou | 0.194 [0.166, 0.221] |
| unet_seed1-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.065 [-0.122, 0.241] |
| unet_seed1-vlm_a_ep6 | wall_l | r_sys_centered | 0.143 [-0.110, 0.358] |
| unet_seed1-vlm_a_ep6 | wall_r | mean_iou | 0.154 [0.121, 0.183] |
| unet_seed1-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.134 [-0.068, 0.309] |
| unet_seed1-vlm_a_ep6 | wall_r | r_sys_centered | 0.069 [-0.255, 0.365] |
| unet_seed2-vlm_a_ep6 | lv | mean_iou | 0.097 [0.082, 0.112] |
| unet_seed2-vlm_a_ep6 | lv | r_sys_uncentered | 0.053 [-0.052, 0.150] |
| unet_seed2-vlm_a_ep6 | lv | r_sys_centered | 0.104 [-0.049, 0.253] |
| unet_seed2-vlm_a_ep6 | lv | r_warp_110 | 0.283 [0.168, 0.394] |
| unet_seed2-vlm_a_ep6 | lv | r_warp_090 | 0.435 [0.327, 0.551] |
| unet_seed2-vlm_a_ep6 | la | mean_iou | 0.123 [0.098, 0.147] |
| unet_seed2-vlm_a_ep6 | la | r_sys_uncentered | 0.151 [-0.001, 0.297] |
| unet_seed2-vlm_a_ep6 | la | r_sys_centered | 0.219 [-0.044, 0.461] |
| unet_seed2-vlm_a_ep6 | la | r_warp_110 | 0.224 [0.069, 0.390] |
| unet_seed2-vlm_a_ep6 | la | r_warp_090 | 0.348 [0.182, 0.508] |
| unet_seed2-vlm_a_ep6 | wall_l | mean_iou | 0.205 [0.179, 0.231] |
| unet_seed2-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.074 [-0.076, 0.219] |
| unet_seed2-vlm_a_ep6 | wall_l | r_sys_centered | 0.192 [0.004, 0.361] |
| unet_seed2-vlm_a_ep6 | wall_r | mean_iou | 0.154 [0.120, 0.184] |
| unet_seed2-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.228 [0.102, 0.347] |
| unet_seed2-vlm_a_ep6 | wall_r | r_sys_centered | 0.242 [0.069, 0.418] |
| detector_seed1-vlm_a_ep6 | lv | mean_iou | 0.097 [0.083, 0.110] |
| detector_seed1-vlm_a_ep6 | lv | r_sys_uncentered | 0.025 [-0.082, 0.125] |
| detector_seed1-vlm_a_ep6 | lv | r_sys_centered | 0.098 [-0.040, 0.231] |
| detector_seed1-vlm_a_ep6 | lv | r_warp_110 | 0.163 [0.046, 0.272] |
| detector_seed1-vlm_a_ep6 | lv | r_warp_090 | 0.416 [0.306, 0.530] |
| detector_seed1-vlm_a_ep6 | la | mean_iou | 0.128 [0.107, 0.150] |
| detector_seed1-vlm_a_ep6 | la | r_sys_uncentered | 0.195 [0.063, 0.320] |
| detector_seed1-vlm_a_ep6 | la | r_sys_centered | 0.266 [0.065, 0.477] |
| detector_seed1-vlm_a_ep6 | la | r_warp_110 | 0.169 [0.024, 0.331] |
| detector_seed1-vlm_a_ep6 | la | r_warp_090 | 0.377 [0.203, 0.539] |
| detector_seed1-vlm_a_ep6 | wall_l | mean_iou | 0.179 [0.153, 0.206] |
| detector_seed1-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.035 [-0.122, 0.189] |
| detector_seed1-vlm_a_ep6 | wall_l | r_sys_centered | 0.140 [-0.051, 0.315] |
| detector_seed1-vlm_a_ep6 | wall_r | mean_iou | 0.141 [0.115, 0.166] |
| detector_seed1-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.215 [0.055, 0.355] |
| detector_seed1-vlm_a_ep6 | wall_r | r_sys_centered | 0.163 [-0.099, 0.404] |
| detector_seed2-vlm_a_ep6 | lv | mean_iou | 0.099 [0.085, 0.112] |
| detector_seed2-vlm_a_ep6 | lv | r_sys_uncentered | 0.016 [-0.096, 0.120] |
| detector_seed2-vlm_a_ep6 | lv | r_sys_centered | 0.078 [-0.068, 0.225] |
| detector_seed2-vlm_a_ep6 | lv | r_warp_110 | 0.193 [0.074, 0.315] |
| detector_seed2-vlm_a_ep6 | lv | r_warp_090 | 0.410 [0.297, 0.521] |
| detector_seed2-vlm_a_ep6 | la | mean_iou | 0.128 [0.109, 0.149] |
| detector_seed2-vlm_a_ep6 | la | r_sys_uncentered | 0.185 [0.030, 0.339] |
| detector_seed2-vlm_a_ep6 | la | r_sys_centered | 0.225 [-0.021, 0.459] |
| detector_seed2-vlm_a_ep6 | la | r_warp_110 | 0.142 [-0.010, 0.314] |
| detector_seed2-vlm_a_ep6 | la | r_warp_090 | 0.326 [0.159, 0.478] |
| detector_seed2-vlm_a_ep6 | wall_l | mean_iou | 0.180 [0.155, 0.207] |
| detector_seed2-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.098 [-0.082, 0.267] |
| detector_seed2-vlm_a_ep6 | wall_l | r_sys_centered | 0.258 [0.008, 0.490] |
| detector_seed2-vlm_a_ep6 | wall_r | mean_iou | 0.133 [0.107, 0.157] |
| detector_seed2-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.195 [0.038, 0.341] |
| detector_seed2-vlm_a_ep6 | wall_r | r_sys_centered | 0.180 [-0.076, 0.447] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | lv | r_sys_centered | 0.094 [-0.049, 0.230] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | la | r_sys_centered | 0.263 [0.014, 0.513] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | wall_l | r_sys_centered | 0.191 [-0.017, 0.382] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | wall_r | r_sys_centered | 0.197 [-0.012, 0.409] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | lv | r_sys_centered | 0.079 [-0.062, 0.215] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | la | r_sys_centered | 0.258 [0.042, 0.474] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | wall_l | r_sys_centered | 0.190 [0.001, 0.361] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | wall_r | r_sys_centered | 0.154 [-0.090, 0.402] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | lv | r_sys_centered | 0.078 [-0.033, 0.184] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | la | r_sys_centered | 0.167 [-0.054, 0.396] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | wall_l | r_sys_centered | 0.092 [-0.054, 0.228] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | wall_r | r_sys_centered | 0.155 [-0.101, 0.426] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | lv | r_sys_centered | 0.019 [-0.043, 0.077] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | la | r_sys_centered | 0.081 [-0.033, 0.189] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | wall_l | r_sys_centered | 0.107 [0.000, 0.210] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | wall_r | r_sys_centered | 0.136 [-0.026, 0.293] |

GIF case rule (vlm_a_ep6): 28 candidate A4C Good views; selected ratio 0.809.
