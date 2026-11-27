# Analysis summary (val split)

50 patients, 200 frames. Patient-level paired cluster bootstrap, 2000 resamples, seed 0, percentile 95% intervals. Responsiveness and box-derived contraction read "not interpretable" where the arm's mean IoU does not exceed the prior's.

## lv

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.562 [0.530, 0.592] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.570 [0.538, 0.599] | 0.007 [0.001, 0.014] | - | - | - |
| zeroshot | 0.051 [0.041, 0.063] | -0.511 [-0.537, -0.482] | not interpretable | not interpretable | - |
| vlm_a_ep1 | 0.739 [0.716, 0.759] | 0.177 [0.150, 0.203] | 0.562 [0.424, 0.693] | 0.351 [0.137, 0.561] | 0.668 [0.517, 0.810] |
| vlm_a_ep2 | 0.781 [0.766, 0.794] | 0.219 [0.191, 0.247] | 0.693 [0.617, 0.780] | 0.447 [0.303, 0.601] | 0.556 [0.430, 0.675] |
| vlm_a_ep3 | 0.802 [0.789, 0.815] | 0.240 [0.214, 0.268] | 0.717 [0.612, 0.819] | 0.496 [0.317, 0.671] | 0.592 [0.475, 0.701] |
| vlm_a_ep4 | 0.769 [0.749, 0.787] | 0.207 [0.180, 0.234] | 0.710 [0.589, 0.818] | 0.526 [0.337, 0.701] | 0.647 [0.547, 0.745] |
| vlm_a_ep5 | 0.801 [0.787, 0.814] | 0.239 [0.214, 0.265] | 0.716 [0.629, 0.802] | 0.514 [0.371, 0.670] | 0.551 [0.447, 0.646] |
| vlm_a_ep6 | 0.809 [0.795, 0.822] | 0.247 [0.221, 0.275] | 0.759 [0.662, 0.856] | 0.541 [0.392, 0.692] | 0.576 [0.456, 0.681] |
| vlm_a_seed1_ep3 | 0.798 [0.783, 0.813] | 0.236 [0.209, 0.263] | 0.736 [0.656, 0.817] | 0.487 [0.356, 0.624] | 0.577 [0.474, 0.674] |
| vlm_a_seed1_ep6 | 0.809 [0.796, 0.822] | 0.247 [0.220, 0.276] | 0.743 [0.662, 0.829] | 0.482 [0.358, 0.618] | 0.573 [0.445, 0.680] |
| vlm_a_vt_ep3 | 0.868 [0.855, 0.881] | 0.306 [0.276, 0.337] | 0.906 [0.846, 0.965] | 0.757 [0.683, 0.830] | 0.701 [0.647, 0.752] |
| vlm_a_vt_ep6 | 0.874 [0.863, 0.885] | 0.312 [0.282, 0.342] | 0.911 [0.859, 0.959] | 0.768 [0.687, 0.847] | 0.721 [0.656, 0.780] |
| vlm_a_vt_seed1_ep3 | 0.872 [0.860, 0.883] | 0.309 [0.280, 0.341] | 0.932 [0.880, 0.980] | 0.800 [0.721, 0.875] | 0.675 [0.624, 0.729] |
| vlm_a_vt_seed1_ep6 | 0.878 [0.867, 0.889] | 0.316 [0.286, 0.346] | 0.936 [0.897, 0.972] | 0.798 [0.719, 0.871] | 0.721 [0.673, 0.767] |
| vlm_b_ep3 | 0.741 [0.722, 0.760] | 0.179 [0.156, 0.201] | 0.521 [0.428, 0.613] | 0.409 [0.255, 0.554] | 0.341 [0.200, 0.488] |
| vlm_b_ep6 | 0.729 [0.705, 0.751] | 0.167 [0.143, 0.191] | 0.510 [0.427, 0.599] | 0.363 [0.230, 0.486] | 0.299 [0.145, 0.460] |
| vlm_c_ep3 | 0.801 [0.786, 0.814] | 0.239 [0.214, 0.265] | 0.706 [0.609, 0.811] | 0.457 [0.315, 0.613] | 0.552 [0.434, 0.650] |
| vlm_c_ep6 | 0.817 [0.803, 0.831] | 0.255 [0.231, 0.281] | 0.720 [0.644, 0.800] | 0.471 [0.371, 0.574] | 0.527 [0.411, 0.621] |
| detector | 0.885 [0.871, 0.898] | 0.323 [0.293, 0.354] | 0.868 [0.740, 0.966] | 0.676 [0.444, 0.869] | 0.755 [0.693, 0.812] |
| detector_seed1 | 0.885 [0.869, 0.899] | 0.323 [0.291, 0.355] | 0.851 [0.717, 0.955] | 0.640 [0.399, 0.838] | 0.758 [0.706, 0.806] |
| detector_seed2 | 0.890 [0.877, 0.901] | 0.328 [0.298, 0.359] | 0.921 [0.854, 0.976] | 0.771 [0.632, 0.891] | 0.751 [0.701, 0.797] |
| unet | 0.888 [0.875, 0.901] | 0.326 [0.298, 0.355] | 0.931 [0.868, 0.986] | 0.769 [0.637, 0.881] | 0.855 [0.829, 0.880] |
| unet_seed1 | 0.893 [0.879, 0.905] | 0.330 [0.301, 0.361] | 0.958 [0.902, 1.009] | 0.824 [0.701, 0.927] | 0.831 [0.789, 0.866] |
| unet_seed2 | 0.891 [0.877, 0.903] | 0.329 [0.300, 0.358] | 0.952 [0.882, 1.006] | 0.807 [0.655, 0.923] | 0.828 [0.794, 0.865] |
| detector_b100 | 0.864 [0.844, 0.880] | 0.302 [0.270, 0.333] | 0.737 [0.450, 0.913] | 0.460 [-0.038, 0.783] | 0.650 [0.598, 0.701] |

## la

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.408 [0.369, 0.446] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| prior_ref | 0.411 [0.372, 0.448] | 0.003 [-0.004, 0.009] | - | - | - |
| zeroshot | 0.000 [0.000, 0.001] | -0.408 [-0.446, -0.369] | not interpretable | not interpretable | - |
| vlm_a_ep1 | 0.632 [0.604, 0.656] | 0.224 [0.182, 0.265] | 0.454 [0.315, 0.579] | 0.350 [0.132, 0.548] | 0.475 [0.282, 0.658] |
| vlm_a_ep2 | 0.685 [0.661, 0.709] | 0.277 [0.235, 0.318] | 0.647 [0.532, 0.749] | 0.514 [0.340, 0.678] | 0.583 [0.442, 0.722] |
| vlm_a_ep3 | 0.702 [0.677, 0.724] | 0.294 [0.255, 0.333] | 0.745 [0.620, 0.859] | 0.654 [0.447, 0.838] | 0.659 [0.493, 0.823] |
| vlm_a_ep4 | 0.702 [0.675, 0.728] | 0.294 [0.250, 0.337] | 0.711 [0.587, 0.826] | 0.576 [0.377, 0.767] | 0.633 [0.491, 0.780] |
| vlm_a_ep5 | 0.694 [0.667, 0.717] | 0.286 [0.244, 0.326] | 0.753 [0.625, 0.863] | 0.721 [0.535, 0.882] | 0.629 [0.460, 0.793] |
| vlm_a_ep6 | 0.723 [0.698, 0.746] | 0.315 [0.272, 0.355] | 0.784 [0.674, 0.886] | 0.770 [0.604, 0.922] | 0.640 [0.499, 0.795] |
| vlm_a_seed1_ep3 | 0.713 [0.687, 0.737] | 0.305 [0.265, 0.346] | 0.710 [0.617, 0.797] | 0.589 [0.442, 0.746] | 0.668 [0.494, 0.844] |
| vlm_a_seed1_ep6 | 0.728 [0.707, 0.748] | 0.321 [0.278, 0.361] | 0.722 [0.619, 0.813] | 0.532 [0.357, 0.699] | 0.758 [0.573, 0.941] |
| vlm_a_vt_ep3 | 0.826 [0.809, 0.841] | 0.418 [0.377, 0.458] | 0.821 [0.754, 0.882] | 0.632 [0.509, 0.737] | 0.812 [0.734, 0.884] |
| vlm_a_vt_ep6 | 0.840 [0.824, 0.853] | 0.432 [0.392, 0.471] | 0.881 [0.834, 0.925] | 0.720 [0.627, 0.804] | 0.761 [0.670, 0.848] |
| vlm_a_vt_seed1_ep3 | 0.840 [0.826, 0.853] | 0.432 [0.390, 0.474] | 0.866 [0.804, 0.924] | 0.753 [0.653, 0.842] | 0.751 [0.668, 0.830] |
| vlm_a_vt_seed1_ep6 | 0.835 [0.819, 0.849] | 0.427 [0.385, 0.467] | 0.883 [0.833, 0.932] | 0.750 [0.655, 0.831] | 0.806 [0.743, 0.870] |
| vlm_b_ep3 | 0.621 [0.592, 0.648] | 0.213 [0.179, 0.248] | 0.458 [0.327, 0.579] | 0.366 [0.208, 0.522] | 0.504 [0.340, 0.672] |
| vlm_b_ep6 | 0.618 [0.586, 0.647] | 0.210 [0.174, 0.246] | 0.450 [0.336, 0.559] | 0.327 [0.152, 0.494] | 0.442 [0.270, 0.620] |
| vlm_c_ep3 | 0.711 [0.686, 0.732] | 0.303 [0.262, 0.343] | 0.726 [0.595, 0.848] | 0.565 [0.356, 0.750] | 0.681 [0.551, 0.810] |
| vlm_c_ep6 | 0.723 [0.699, 0.744] | 0.315 [0.273, 0.356] | 0.761 [0.652, 0.866] | 0.622 [0.415, 0.792] | 0.547 [0.407, 0.689] |
| detector | 0.849 [0.836, 0.860] | 0.441 [0.401, 0.481] | 0.852 [0.804, 0.898] | 0.686 [0.601, 0.767] | 0.810 [0.766, 0.852] |
| detector_seed1 | 0.842 [0.826, 0.855] | 0.434 [0.394, 0.474] | 0.864 [0.792, 0.951] | 0.710 [0.594, 0.842] | 0.854 [0.797, 0.906] |
| detector_seed2 | 0.845 [0.832, 0.858] | 0.437 [0.397, 0.477] | 0.883 [0.804, 0.982] | 0.743 [0.607, 0.896] | 0.785 [0.723, 0.844] |
| unet | 0.856 [0.845, 0.866] | 0.448 [0.411, 0.487] | 0.888 [0.839, 0.931] | 0.764 [0.685, 0.836] | 0.865 [0.819, 0.910] |
| unet_seed1 | 0.852 [0.840, 0.863] | 0.444 [0.406, 0.482] | 0.892 [0.848, 0.934] | 0.755 [0.673, 0.831] | 0.893 [0.831, 0.952] |
| unet_seed2 | 0.849 [0.835, 0.861] | 0.441 [0.401, 0.479] | 0.888 [0.837, 0.935] | 0.720 [0.630, 0.803] | 0.964 [0.930, 0.998] |
| detector_b100 | 0.825 [0.813, 0.836] | 0.417 [0.376, 0.458] | 0.796 [0.736, 0.853] | 0.591 [0.479, 0.684] | 0.818 [0.775, 0.864] |

## wall_l

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.281 [0.233, 0.325] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.285 [0.237, 0.329] | 0.004 [-0.007, 0.014] | - | - | - |
| zeroshot | 0.001 [0.000, 0.002] | -0.281 [-0.324, -0.233] | not interpretable | not interpretable | - |
| vlm_a_ep1 | 0.505 [0.477, 0.533] | 0.223 [0.185, 0.263] | 0.508 [0.327, 0.676] | 0.580 [0.319, 0.835] | - |
| vlm_a_ep2 | 0.553 [0.528, 0.580] | 0.271 [0.228, 0.313] | 0.650 [0.509, 0.780] | 0.477 [0.268, 0.684] | - |
| vlm_a_ep3 | 0.595 [0.573, 0.619] | 0.314 [0.271, 0.360] | 0.698 [0.573, 0.819] | 0.507 [0.302, 0.718] | - |
| vlm_a_ep4 | 0.582 [0.559, 0.606] | 0.301 [0.260, 0.344] | 0.783 [0.639, 0.925] | 0.567 [0.327, 0.802] | - |
| vlm_a_ep5 | 0.598 [0.578, 0.621] | 0.317 [0.276, 0.359] | 0.759 [0.629, 0.889] | 0.520 [0.320, 0.723] | - |
| vlm_a_ep6 | 0.623 [0.602, 0.646] | 0.342 [0.302, 0.386] | 0.760 [0.650, 0.881] | 0.541 [0.337, 0.751] | - |
| vlm_a_seed1_ep3 | 0.591 [0.565, 0.618] | 0.309 [0.268, 0.354] | 0.741 [0.590, 0.881] | 0.516 [0.269, 0.743] | - |
| vlm_a_seed1_ep6 | 0.619 [0.598, 0.641] | 0.338 [0.295, 0.382] | 0.727 [0.602, 0.844] | 0.446 [0.267, 0.628] | - |
| vlm_a_vt_ep3 | 0.744 [0.725, 0.764] | 0.463 [0.417, 0.510] | 0.930 [0.864, 0.994] | 0.703 [0.595, 0.803] | - |
| vlm_a_vt_ep6 | 0.750 [0.732, 0.768] | 0.469 [0.423, 0.518] | 0.914 [0.853, 0.974] | 0.737 [0.631, 0.833] | - |
| vlm_a_vt_seed1_ep3 | 0.741 [0.724, 0.758] | 0.460 [0.416, 0.507] | 0.835 [0.762, 0.910] | 0.604 [0.503, 0.705] | - |
| vlm_a_vt_seed1_ep6 | 0.751 [0.735, 0.766] | 0.470 [0.425, 0.518] | 0.871 [0.794, 0.950] | 0.659 [0.544, 0.768] | - |
| vlm_b_ep3 | 0.488 [0.454, 0.523] | 0.206 [0.169, 0.244] | 0.601 [0.477, 0.732] | 0.394 [0.196, 0.602] | - |
| vlm_b_ep6 | 0.471 [0.436, 0.506] | 0.190 [0.149, 0.229] | 0.596 [0.450, 0.738] | 0.448 [0.227, 0.663] | - |
| vlm_c_ep3 | 0.601 [0.577, 0.626] | 0.319 [0.279, 0.362] | 0.726 [0.590, 0.865] | 0.533 [0.305, 0.770] | - |
| vlm_c_ep6 | 0.614 [0.592, 0.636] | 0.332 [0.292, 0.375] | 0.677 [0.544, 0.802] | 0.454 [0.264, 0.641] | - |
| detector | 0.759 [0.743, 0.775] | 0.478 [0.435, 0.524] | 0.881 [0.799, 0.962] | 0.749 [0.582, 0.908] | - |
| detector_seed1 | 0.756 [0.739, 0.773] | 0.474 [0.429, 0.521] | 0.884 [0.796, 0.967] | 0.732 [0.572, 0.877] | - |
| detector_seed2 | 0.757 [0.740, 0.774] | 0.476 [0.430, 0.522] | 0.871 [0.785, 0.956] | 0.698 [0.516, 0.864] | - |
| unet | 0.774 [0.752, 0.794] | 0.492 [0.447, 0.540] | 0.917 [0.851, 0.985] | 0.794 [0.687, 0.895] | - |
| unet_seed1 | 0.783 [0.764, 0.800] | 0.501 [0.455, 0.551] | 0.893 [0.824, 0.962] | 0.744 [0.630, 0.848] | - |
| unet_seed2 | 0.784 [0.765, 0.802] | 0.503 [0.457, 0.552] | 0.942 [0.865, 1.015] | 0.789 [0.655, 0.907] | - |
| detector_b100 | 0.706 [0.682, 0.729] | 0.425 [0.380, 0.472] | 0.801 [0.668, 0.920] | 0.728 [0.458, 0.972] | - |

## wall_r

| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | R_warp 1.10 |
|---|---|---|---|---|---|
| prior | 0.295 [0.251, 0.341] | - | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | - |
| prior_ref | 0.297 [0.254, 0.340] | 0.002 [-0.006, 0.010] | - | - | - |
| zeroshot | 0.003 [0.001, 0.005] | -0.292 [-0.337, -0.249] | not interpretable | not interpretable | - |
| vlm_a_ep1 | 0.486 [0.454, 0.515] | 0.192 [0.144, 0.238] | 0.363 [0.226, 0.503] | 0.262 [0.093, 0.420] | - |
| vlm_a_ep2 | 0.539 [0.506, 0.568] | 0.244 [0.193, 0.293] | 0.506 [0.391, 0.634] | 0.378 [0.249, 0.523] | - |
| vlm_a_ep3 | 0.573 [0.543, 0.600] | 0.278 [0.231, 0.326] | 0.542 [0.429, 0.663] | 0.407 [0.265, 0.545] | - |
| vlm_a_ep4 | 0.560 [0.527, 0.589] | 0.265 [0.215, 0.314] | 0.598 [0.478, 0.717] | 0.513 [0.341, 0.667] | - |
| vlm_a_ep5 | 0.561 [0.529, 0.592] | 0.266 [0.218, 0.312] | 0.611 [0.490, 0.724] | 0.469 [0.295, 0.627] | - |
| vlm_a_ep6 | 0.595 [0.561, 0.626] | 0.300 [0.250, 0.353] | 0.633 [0.515, 0.751] | 0.498 [0.342, 0.647] | - |
| vlm_a_seed1_ep3 | 0.570 [0.538, 0.600] | 0.276 [0.228, 0.323] | 0.569 [0.456, 0.684] | 0.353 [0.201, 0.492] | - |
| vlm_a_seed1_ep6 | 0.587 [0.552, 0.617] | 0.292 [0.241, 0.342] | 0.638 [0.518, 0.773] | 0.469 [0.296, 0.647] | - |
| vlm_a_vt_ep3 | 0.691 [0.667, 0.714] | 0.396 [0.349, 0.444] | 0.719 [0.623, 0.807] | 0.545 [0.393, 0.687] | - |
| vlm_a_vt_ep6 | 0.702 [0.681, 0.722] | 0.407 [0.362, 0.453] | 0.808 [0.719, 0.888] | 0.648 [0.513, 0.782] | - |
| vlm_a_vt_seed1_ep3 | 0.696 [0.671, 0.717] | 0.401 [0.354, 0.447] | 0.797 [0.708, 0.888] | 0.665 [0.533, 0.792] | - |
| vlm_a_vt_seed1_ep6 | 0.711 [0.688, 0.731] | 0.416 [0.369, 0.463] | 0.823 [0.738, 0.903] | 0.685 [0.552, 0.810] | - |
| vlm_b_ep3 | 0.478 [0.444, 0.508] | 0.183 [0.144, 0.219] | 0.391 [0.271, 0.518] | 0.227 [0.038, 0.403] | - |
| vlm_b_ep6 | 0.482 [0.446, 0.516] | 0.188 [0.147, 0.226] | 0.455 [0.346, 0.557] | 0.303 [0.133, 0.457] | - |
| vlm_c_ep3 | 0.564 [0.534, 0.590] | 0.269 [0.223, 0.314] | 0.492 [0.388, 0.607] | 0.333 [0.198, 0.462] | - |
| vlm_c_ep6 | 0.581 [0.549, 0.610] | 0.286 [0.240, 0.330] | 0.487 [0.376, 0.610] | 0.309 [0.169, 0.462] | - |
| detector | 0.727 [0.706, 0.747] | 0.432 [0.393, 0.472] | 0.906 [0.811, 0.982] | 0.810 [0.664, 0.943] | - |
| detector_seed1 | 0.728 [0.706, 0.749] | 0.433 [0.392, 0.475] | 0.875 [0.779, 0.954] | 0.759 [0.613, 0.888] | - |
| detector_seed2 | 0.721 [0.699, 0.742] | 0.426 [0.387, 0.466] | 0.885 [0.784, 0.975] | 0.739 [0.578, 0.890] | - |
| unet | 0.726 [0.698, 0.754] | 0.431 [0.390, 0.475] | 0.902 [0.760, 1.062] | 0.845 [0.619, 1.088] | - |
| unet_seed1 | 0.735 [0.710, 0.760] | 0.440 [0.395, 0.489] | 0.977 [0.833, 1.145] | 0.963 [0.728, 1.228] | - |
| unet_seed2 | 0.729 [0.701, 0.756] | 0.434 [0.385, 0.485] | 0.915 [0.757, 1.099] | 0.840 [0.574, 1.138] | - |
| detector_b100 | 0.633 [0.602, 0.663] | 0.338 [0.300, 0.377] | 0.615 [0.347, 0.811] | 0.399 [0.004, 0.732] | - |

## Box-derived contraction (LV)

| arm | area change, ratio of means to truth | Spearman with truth | bottom-edge excursion MAE (mm) |
|---|---|---|---|
| prior | 0.000 [0.000, 0.000] | - | 7.76 [6.91, 8.57] |
| zeroshot | not interpretable | not interpretable | not interpretable |
| vlm_a_ep1 | 0.606 [0.497, 0.713] | 0.302 [0.097, 0.482] | 5.13 [4.19, 6.21] |
| vlm_a_ep2 | 0.769 [0.695, 0.849] | 0.375 [0.175, 0.547] | 3.35 [2.74, 3.98] |
| vlm_a_ep3 | 0.793 [0.703, 0.883] | 0.347 [0.117, 0.539] | 3.41 [2.65, 4.29] |
| vlm_a_ep4 | 0.727 [0.605, 0.833] | 0.418 [0.203, 0.604] | 4.09 [3.02, 5.35] |
| vlm_a_ep5 | 0.789 [0.698, 0.872] | 0.424 [0.207, 0.603] | 3.36 [2.58, 4.25] |
| vlm_a_ep6 | 0.813 [0.724, 0.903] | 0.428 [0.226, 0.596] | 3.17 [2.47, 3.93] |
| vlm_a_seed1_ep3 | 0.830 [0.754, 0.907] | 0.373 [0.171, 0.546] | 3.39 [2.70, 4.18] |
| vlm_a_seed1_ep6 | 0.842 [0.766, 0.920] | 0.375 [0.156, 0.564] | 3.02 [2.46, 3.67] |
| vlm_a_vt_ep3 | 0.962 [0.903, 1.022] | 0.720 [0.573, 0.829] | 1.59 [1.25, 2.02] |
| vlm_a_vt_ep6 | 0.958 [0.910, 1.002] | 0.799 [0.665, 0.884] | 1.61 [1.36, 1.92] |
| vlm_a_vt_seed1_ep3 | 0.975 [0.915, 1.028] | 0.739 [0.593, 0.847] | 1.43 [1.22, 1.65] |
| vlm_a_vt_seed1_ep6 | 0.983 [0.941, 1.023] | 0.814 [0.699, 0.888] | 1.39 [1.19, 1.60] |
| vlm_b_ep3 | 0.569 [0.473, 0.665] | 0.193 [-0.033, 0.398] | 4.80 [3.90, 5.78] |
| vlm_b_ep6 | 0.550 [0.446, 0.650] | 0.207 [0.014, 0.384] | 4.98 [4.10, 5.96] |
| vlm_c_ep3 | 0.752 [0.665, 0.841] | 0.317 [0.087, 0.517] | 3.27 [2.60, 3.99] |
| vlm_c_ep6 | 0.795 [0.719, 0.871] | 0.401 [0.168, 0.594] | 2.79 [2.31, 3.31] |
| detector | 0.942 [0.855, 1.009] | 0.788 [0.662, 0.872] | 1.99 [1.37, 3.04] |
| detector_seed1 | 0.921 [0.816, 0.995] | 0.768 [0.621, 0.866] | 1.91 [1.27, 2.99] |
| detector_seed2 | 0.969 [0.929, 1.007] | 0.830 [0.736, 0.886] | 1.50 [1.27, 1.76] |
| unet | 0.978 [0.929, 1.029] | 0.759 [0.631, 0.854] | 1.14 [0.96, 1.32] |
| unet_seed1 | 0.998 [0.955, 1.044] | 0.807 [0.682, 0.893] | 1.13 [0.94, 1.33] |
| unet_seed2 | 0.986 [0.941, 1.032] | 0.779 [0.643, 0.877] | 1.11 [0.92, 1.31] |
| detector_b100 | 0.778 [0.496, 0.941] | 0.663 [0.467, 0.803] | 2.53 [1.44, 4.52] |

## Precondition L and primary endpoints

Precondition L (vlm_a_ep6 minus prior, LV mean IoU): 0.247 [0.221, 0.275] -> holds.
LA (reported, not a condition): 0.315 [0.272, 0.355].

P1: U-Net - VLM-A (main) (R_sys centered, LV): 0.228 [0.106, 0.355]
P2: detector - VLM-A (main) (R_sys centered, LV): 0.135 [-0.050, 0.287]
P1 leaving out one patient: 0.187 (without patient0297) to 0.247 (without patient0280)
P2 leaving out one patient: 0.113 (without patient0291) to 0.209 (without patient0297)

## Contrasts (A minus B)

| contrast | struct | metric | difference |
|---|---|---|---|
| unet-vlm_a_ep6 | lv | mean_iou | 0.079 [0.067, 0.091] |
| unet-vlm_a_ep6 | lv | r_sys_uncentered | 0.172 [0.093, 0.252] |
| unet-vlm_a_ep6 | lv | r_sys_centered | 0.228 [0.106, 0.355] |
| unet-vlm_a_ep6 | lv | r_warp_110 | 0.279 [0.174, 0.396] |
| unet-vlm_a_ep6 | lv | r_warp_090 | 0.375 [0.287, 0.458] |
| unet-vlm_a_ep6 | la | mean_iou | 0.133 [0.113, 0.155] |
| unet-vlm_a_ep6 | la | r_sys_uncentered | 0.104 [0.004, 0.204] |
| unet-vlm_a_ep6 | la | r_sys_centered | -0.006 [-0.156, 0.160] |
| unet-vlm_a_ep6 | la | r_warp_110 | 0.225 [0.082, 0.359] |
| unet-vlm_a_ep6 | la | r_warp_090 | 0.470 [0.306, 0.616] |
| unet-vlm_a_ep6 | wall_l | mean_iou | 0.150 [0.124, 0.176] |
| unet-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.157 [0.065, 0.259] |
| unet-vlm_a_ep6 | wall_l | r_sys_centered | 0.253 [0.077, 0.436] |
| unet-vlm_a_ep6 | wall_r | mean_iou | 0.130 [0.097, 0.165] |
| unet-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.268 [0.101, 0.450] |
| unet-vlm_a_ep6 | wall_r | r_sys_centered | 0.348 [0.109, 0.611] |
| detector-vlm_a_ep6 | lv | mean_iou | 0.076 [0.063, 0.089] |
| detector-vlm_a_ep6 | lv | r_sys_uncentered | 0.109 [0.002, 0.203] |
| detector-vlm_a_ep6 | lv | r_sys_centered | 0.135 [-0.050, 0.287] |
| detector-vlm_a_ep6 | lv | r_warp_110 | 0.179 [0.071, 0.294] |
| detector-vlm_a_ep6 | lv | r_warp_090 | 0.341 [0.259, 0.424] |
| detector-vlm_a_ep6 | la | mean_iou | 0.126 [0.106, 0.148] |
| detector-vlm_a_ep6 | la | r_sys_uncentered | 0.068 [-0.037, 0.181] |
| detector-vlm_a_ep6 | la | r_sys_centered | -0.084 [-0.248, 0.082] |
| detector-vlm_a_ep6 | la | r_warp_110 | 0.170 [0.012, 0.314] |
| detector-vlm_a_ep6 | la | r_warp_090 | 0.443 [0.299, 0.574] |
| detector-vlm_a_ep6 | wall_l | mean_iou | 0.136 [0.115, 0.158] |
| detector-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.121 [-0.006, 0.255] |
| detector-vlm_a_ep6 | wall_l | r_sys_centered | 0.208 [0.024, 0.391] |
| detector-vlm_a_ep6 | wall_r | mean_iou | 0.131 [0.101, 0.160] |
| detector-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.273 [0.156, 0.376] |
| detector-vlm_a_ep6 | wall_r | r_sys_centered | 0.312 [0.142, 0.478] |
| unet-detector | lv | mean_iou | 0.003 [-0.005, 0.010] |
| unet-detector | lv | r_sys_uncentered | 0.063 [-0.017, 0.193] |
| unet-detector | lv | r_sys_centered | 0.093 [-0.068, 0.348] |
| unet-detector | lv | r_warp_110 | 0.100 [0.041, 0.157] |
| unet-detector | lv | r_warp_090 | 0.034 [-0.005, 0.075] |
| unet-detector | la | mean_iou | 0.007 [-0.002, 0.017] |
| unet-detector | la | r_sys_uncentered | 0.036 [-0.014, 0.085] |
| unet-detector | la | r_sys_centered | 0.078 [-0.011, 0.165] |
| unet-detector | la | r_warp_110 | 0.055 [-0.000, 0.112] |
| unet-detector | la | r_warp_090 | 0.027 [-0.035, 0.086] |
| unet-detector | wall_l | mean_iou | 0.015 [0.001, 0.027] |
| unet-detector | wall_l | r_sys_uncentered | 0.036 [-0.035, 0.111] |
| unet-detector | wall_l | r_sys_centered | 0.045 [-0.071, 0.177] |
| unet-detector | wall_r | mean_iou | -0.001 [-0.024, 0.020] |
| unet-detector | wall_r | r_sys_uncentered | -0.005 [-0.108, 0.123] |
| unet-detector | wall_r | r_sys_centered | 0.035 [-0.153, 0.241] |
| vlm_a_ep6-vlm_a_ep3 | lv | mean_iou | 0.007 [-0.001, 0.014] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_sys_uncentered | 0.042 [-0.018, 0.113] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_sys_centered | 0.045 [-0.056, 0.159] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_warp_110 | -0.016 [-0.080, 0.048] |
| vlm_a_ep6-vlm_a_ep3 | lv | r_warp_090 | 0.036 [-0.068, 0.133] |
| vlm_a_ep6-vlm_a_ep3 | la | mean_iou | 0.021 [0.010, 0.032] |
| vlm_a_ep6-vlm_a_ep3 | la | r_sys_uncentered | 0.039 [-0.021, 0.093] |
| vlm_a_ep6-vlm_a_ep3 | la | r_sys_centered | 0.117 [0.021, 0.216] |
| vlm_a_ep6-vlm_a_ep3 | la | r_warp_110 | -0.019 [-0.175, 0.123] |
| vlm_a_ep6-vlm_a_ep3 | la | r_warp_090 | -0.056 [-0.190, 0.077] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | mean_iou | 0.028 [0.012, 0.044] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | r_sys_uncentered | 0.062 [-0.020, 0.157] |
| vlm_a_ep6-vlm_a_ep3 | wall_l | r_sys_centered | 0.034 [-0.081, 0.163] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | mean_iou | 0.023 [0.005, 0.040] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.091 [0.010, 0.175] |
| vlm_a_ep6-vlm_a_ep3 | wall_r | r_sys_centered | 0.091 [-0.035, 0.215] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | mean_iou | 0.065 [0.054, 0.076] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_sys_uncentered | 0.152 [0.078, 0.225] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_sys_centered | 0.227 [0.101, 0.340] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_warp_110 | 0.145 [0.035, 0.266] |
| vlm_a_vt_ep6-vlm_a_ep6 | lv | r_warp_090 | 0.164 [0.093, 0.238] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | mean_iou | 0.116 [0.099, 0.134] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_sys_uncentered | 0.098 [-0.003, 0.213] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_sys_centered | -0.051 [-0.205, 0.105] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_warp_110 | 0.121 [-0.037, 0.279] |
| vlm_a_vt_ep6-vlm_a_ep6 | la | r_warp_090 | 0.236 [0.071, 0.380] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | mean_iou | 0.127 [0.104, 0.151] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.154 [0.037, 0.274] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_l | r_sys_centered | 0.196 [-0.002, 0.384] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | mean_iou | 0.107 [0.083, 0.130] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.174 [0.071, 0.285] |
| vlm_a_vt_ep6-vlm_a_ep6 | wall_r | r_sys_centered | 0.151 [0.013, 0.312] |
| unet-vlm_a_vt_ep6 | lv | mean_iou | 0.014 [0.005, 0.023] |
| unet-vlm_a_vt_ep6 | lv | r_sys_uncentered | 0.020 [-0.031, 0.068] |
| unet-vlm_a_vt_ep6 | lv | r_sys_centered | 0.001 [-0.105, 0.105] |
| unet-vlm_a_vt_ep6 | lv | r_warp_110 | 0.134 [0.071, 0.196] |
| unet-vlm_a_vt_ep6 | lv | r_warp_090 | 0.211 [0.146, 0.269] |
| unet-vlm_a_vt_ep6 | la | mean_iou | 0.016 [0.004, 0.030] |
| unet-vlm_a_vt_ep6 | la | r_sys_uncentered | 0.007 [-0.038, 0.050] |
| unet-vlm_a_vt_ep6 | la | r_sys_centered | 0.044 [-0.028, 0.122] |
| unet-vlm_a_vt_ep6 | la | r_warp_110 | 0.104 [0.014, 0.194] |
| unet-vlm_a_vt_ep6 | la | r_warp_090 | 0.234 [0.146, 0.325] |
| unet-vlm_a_vt_ep6 | wall_l | mean_iou | 0.024 [0.007, 0.040] |
| unet-vlm_a_vt_ep6 | wall_l | r_sys_uncentered | 0.003 [-0.058, 0.067] |
| unet-vlm_a_vt_ep6 | wall_l | r_sys_centered | 0.057 [-0.034, 0.160] |
| unet-vlm_a_vt_ep6 | wall_r | mean_iou | 0.024 [-0.002, 0.048] |
| unet-vlm_a_vt_ep6 | wall_r | r_sys_uncentered | 0.094 [-0.026, 0.240] |
| unet-vlm_a_vt_ep6 | wall_r | r_sys_centered | 0.197 [0.004, 0.417] |
| detector-vlm_a_vt_ep6 | lv | mean_iou | 0.011 [0.002, 0.020] |
| detector-vlm_a_vt_ep6 | lv | r_sys_uncentered | -0.043 [-0.157, 0.039] |
| detector-vlm_a_vt_ep6 | lv | r_sys_centered | -0.092 [-0.301, 0.089] |
| detector-vlm_a_vt_ep6 | lv | r_warp_110 | 0.033 [-0.032, 0.097] |
| detector-vlm_a_vt_ep6 | lv | r_warp_090 | 0.177 [0.098, 0.248] |
| detector-vlm_a_vt_ep6 | la | mean_iou | 0.009 [-0.002, 0.021] |
| detector-vlm_a_vt_ep6 | la | r_sys_uncentered | -0.029 [-0.079, 0.018] |
| detector-vlm_a_vt_ep6 | la | r_sys_centered | -0.033 [-0.126, 0.063] |
| detector-vlm_a_vt_ep6 | la | r_warp_110 | 0.049 [-0.039, 0.143] |
| detector-vlm_a_vt_ep6 | la | r_warp_090 | 0.207 [0.131, 0.290] |
| detector-vlm_a_vt_ep6 | wall_l | mean_iou | 0.009 [-0.005, 0.023] |
| detector-vlm_a_vt_ep6 | wall_l | r_sys_uncentered | -0.033 [-0.107, 0.034] |
| detector-vlm_a_vt_ep6 | wall_l | r_sys_centered | 0.012 [-0.092, 0.110] |
| detector-vlm_a_vt_ep6 | wall_r | mean_iou | 0.025 [0.007, 0.042] |
| detector-vlm_a_vt_ep6 | wall_r | r_sys_uncentered | 0.099 [0.018, 0.172] |
| detector-vlm_a_vt_ep6 | wall_r | r_sys_centered | 0.162 [0.023, 0.302] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | mean_iou | 0.069 [0.058, 0.080] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_sys_uncentered | 0.177 [0.093, 0.258] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_sys_centered | 0.257 [0.128, 0.372] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_warp_110 | 0.145 [0.036, 0.261] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | lv | r_warp_090 | 0.173 [0.092, 0.254] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | mean_iou | 0.112 [0.094, 0.131] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_sys_uncentered | 0.099 [0.000, 0.210] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_sys_centered | -0.021 [-0.165, 0.125] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_warp_110 | 0.166 [-0.001, 0.319] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | la | r_warp_090 | 0.192 [0.033, 0.333] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | mean_iou | 0.128 [0.109, 0.148] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.110 [-0.019, 0.247] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_l | r_sys_centered | 0.118 [-0.083, 0.323] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | mean_iou | 0.116 [0.089, 0.141] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.190 [0.085, 0.297] |
| vlm_a_vt_seed1_ep6-vlm_a_ep6 | wall_r | r_sys_centered | 0.187 [0.040, 0.340] |
| unet-vlm_a_seed1_ep6 | lv | mean_iou | 0.079 [0.065, 0.092] |
| unet-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.188 [0.116, 0.259] |
| unet-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.287 [0.153, 0.427] |
| unet-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.282 [0.184, 0.401] |
| unet-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.364 [0.244, 0.462] |
| unet-vlm_a_seed1_ep6 | la | mean_iou | 0.128 [0.110, 0.146] |
| unet-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.166 [0.079, 0.262] |
| unet-vlm_a_seed1_ep6 | la | r_sys_centered | 0.232 [0.077, 0.396] |
| unet-vlm_a_seed1_ep6 | la | r_warp_110 | 0.108 [-0.069, 0.284] |
| unet-vlm_a_seed1_ep6 | la | r_warp_090 | 0.485 [0.368, 0.592] |
| unet-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.155 [0.132, 0.177] |
| unet-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.190 [0.071, 0.327] |
| unet-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.348 [0.156, 0.546] |
| unet-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.139 [0.103, 0.175] |
| unet-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.264 [0.071, 0.461] |
| unet-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.376 [0.083, 0.662] |
| detector-vlm_a_seed1_ep6 | lv | mean_iou | 0.076 [0.062, 0.090] |
| detector-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.125 [0.016, 0.212] |
| detector-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.194 [-0.008, 0.367] |
| detector-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.182 [0.070, 0.301] |
| detector-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.330 [0.206, 0.433] |
| detector-vlm_a_seed1_ep6 | la | mean_iou | 0.120 [0.102, 0.139] |
| detector-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.130 [0.043, 0.230] |
| detector-vlm_a_seed1_ep6 | la | r_sys_centered | 0.154 [-0.004, 0.314] |
| detector-vlm_a_seed1_ep6 | la | r_warp_110 | 0.052 [-0.126, 0.230] |
| detector-vlm_a_seed1_ep6 | la | r_warp_090 | 0.458 [0.342, 0.568] |
| detector-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.140 [0.122, 0.159] |
| detector-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.154 [0.032, 0.294] |
| detector-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.303 [0.105, 0.499] |
| detector-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.140 [0.108, 0.171] |
| detector-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.268 [0.135, 0.386] |
| detector-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.341 [0.157, 0.532] |
| unet_seed1-vlm_a_seed1_ep6 | lv | mean_iou | 0.083 [0.069, 0.097] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.215 [0.143, 0.286] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.342 [0.204, 0.484] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.259 [0.159, 0.374] |
| unet_seed1-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.397 [0.307, 0.481] |
| unet_seed1-vlm_a_seed1_ep6 | la | mean_iou | 0.124 [0.106, 0.142] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.171 [0.084, 0.268] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_sys_centered | 0.223 [0.060, 0.405] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_warp_110 | 0.135 [-0.038, 0.305] |
| unet_seed1-vlm_a_seed1_ep6 | la | r_warp_090 | 0.495 [0.376, 0.602] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.164 [0.143, 0.183] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.165 [0.047, 0.303] |
| unet_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.298 [0.131, 0.478] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.148 [0.114, 0.183] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.339 [0.153, 0.544] |
| unet_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.494 [0.219, 0.772] |
| detector_seed1-vlm_a_seed1_ep6 | lv | mean_iou | 0.076 [0.059, 0.091] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_sys_uncentered | 0.109 [-0.004, 0.203] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_sys_centered | 0.158 [-0.055, 0.337] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_warp_110 | 0.185 [0.065, 0.320] |
| detector_seed1-vlm_a_seed1_ep6 | lv | r_warp_090 | 0.344 [0.210, 0.450] |
| detector_seed1-vlm_a_seed1_ep6 | la | mean_iou | 0.113 [0.094, 0.135] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_sys_uncentered | 0.142 [0.035, 0.254] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_sys_centered | 0.178 [-0.002, 0.351] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_warp_110 | 0.097 [-0.087, 0.270] |
| detector_seed1-vlm_a_seed1_ep6 | la | r_warp_090 | 0.369 [0.226, 0.492] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | mean_iou | 0.137 [0.117, 0.157] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_uncentered | 0.157 [0.035, 0.304] |
| detector_seed1-vlm_a_seed1_ep6 | wall_l | r_sys_centered | 0.286 [0.087, 0.483] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | mean_iou | 0.141 [0.108, 0.173] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_uncentered | 0.237 [0.103, 0.360] |
| detector_seed1-vlm_a_seed1_ep6 | wall_r | r_sys_centered | 0.290 [0.104, 0.480] |
| unet-vlm_a_ep3 | lv | mean_iou | 0.086 [0.073, 0.098] |
| unet-vlm_a_ep3 | lv | r_sys_uncentered | 0.215 [0.132, 0.302] |
| unet-vlm_a_ep3 | lv | r_sys_centered | 0.273 [0.122, 0.423] |
| unet-vlm_a_ep3 | lv | r_warp_110 | 0.263 [0.156, 0.377] |
| unet-vlm_a_ep3 | lv | r_warp_090 | 0.411 [0.273, 0.523] |
| unet-vlm_a_ep3 | la | mean_iou | 0.154 [0.133, 0.176] |
| unet-vlm_a_ep3 | la | r_sys_uncentered | 0.143 [0.025, 0.265] |
| unet-vlm_a_ep3 | la | r_sys_centered | 0.110 [-0.084, 0.314] |
| unet-vlm_a_ep3 | la | r_warp_110 | 0.206 [0.044, 0.370] |
| unet-vlm_a_ep3 | la | r_warp_090 | 0.414 [0.288, 0.534] |
| unet-vlm_a_ep3 | wall_l | mean_iou | 0.178 [0.154, 0.203] |
| unet-vlm_a_ep3 | wall_l | r_sys_uncentered | 0.219 [0.104, 0.349] |
| unet-vlm_a_ep3 | wall_l | r_sys_centered | 0.287 [0.088, 0.488] |
| unet-vlm_a_ep3 | wall_r | mean_iou | 0.153 [0.122, 0.184] |
| unet-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.360 [0.179, 0.554] |
| unet-vlm_a_ep3 | wall_r | r_sys_centered | 0.438 [0.190, 0.695] |
| detector-vlm_a_ep3 | lv | mean_iou | 0.083 [0.068, 0.096] |
| detector-vlm_a_ep3 | lv | r_sys_uncentered | 0.151 [0.030, 0.254] |
| detector-vlm_a_ep3 | lv | r_sys_centered | 0.180 [-0.044, 0.370] |
| detector-vlm_a_ep3 | lv | r_warp_110 | 0.162 [0.044, 0.281] |
| detector-vlm_a_ep3 | lv | r_warp_090 | 0.377 [0.235, 0.493] |
| detector-vlm_a_ep3 | la | mean_iou | 0.147 [0.125, 0.169] |
| detector-vlm_a_ep3 | la | r_sys_uncentered | 0.107 [-0.011, 0.230] |
| detector-vlm_a_ep3 | la | r_sys_centered | 0.033 [-0.159, 0.238] |
| detector-vlm_a_ep3 | la | r_warp_110 | 0.151 [-0.025, 0.320] |
| detector-vlm_a_ep3 | la | r_warp_090 | 0.387 [0.285, 0.490] |
| detector-vlm_a_ep3 | wall_l | mean_iou | 0.164 [0.142, 0.186] |
| detector-vlm_a_ep3 | wall_l | r_sys_uncentered | 0.183 [0.052, 0.328] |
| detector-vlm_a_ep3 | wall_l | r_sys_centered | 0.242 [0.049, 0.435] |
| detector-vlm_a_ep3 | wall_r | mean_iou | 0.154 [0.128, 0.180] |
| detector-vlm_a_ep3 | wall_r | r_sys_uncentered | 0.364 [0.241, 0.485] |
| detector-vlm_a_ep3 | wall_r | r_sys_centered | 0.403 [0.245, 0.571] |
| vlm_c_ep6-vlm_b_ep6 | lv | mean_iou | 0.088 [0.073, 0.105] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_sys_uncentered | 0.210 [0.143, 0.289] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_sys_centered | 0.108 [-0.034, 0.252] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_warp_110 | 0.228 [0.085, 0.354] |
| vlm_c_ep6-vlm_b_ep6 | lv | r_warp_090 | 0.113 [-0.065, 0.296] |
| vlm_c_ep6-vlm_b_ep6 | la | mean_iou | 0.104 [0.082, 0.128] |
| vlm_c_ep6-vlm_b_ep6 | la | r_sys_uncentered | 0.311 [0.169, 0.455] |
| vlm_c_ep6-vlm_b_ep6 | la | r_sys_centered | 0.295 [0.052, 0.507] |
| vlm_c_ep6-vlm_b_ep6 | la | r_warp_110 | 0.105 [-0.114, 0.316] |
| vlm_c_ep6-vlm_b_ep6 | la | r_warp_090 | 0.150 [-0.017, 0.314] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | mean_iou | 0.142 [0.111, 0.173] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | r_sys_uncentered | 0.081 [-0.072, 0.263] |
| vlm_c_ep6-vlm_b_ep6 | wall_l | r_sys_centered | 0.005 [-0.216, 0.220] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | mean_iou | 0.098 [0.077, 0.120] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | r_sys_uncentered | 0.031 [-0.074, 0.153] |
| vlm_c_ep6-vlm_b_ep6 | wall_r | r_sys_centered | 0.005 [-0.178, 0.209] |
| vlm_a_ep6-vlm_c_ep6 | lv | mean_iou | -0.008 [-0.016, 0.000] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_sys_uncentered | 0.039 [-0.015, 0.089] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_sys_centered | 0.070 [-0.029, 0.165] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_warp_110 | 0.049 [-0.019, 0.114] |
| vlm_a_ep6-vlm_c_ep6 | lv | r_warp_090 | -0.033 [-0.140, 0.060] |
| vlm_a_ep6-vlm_c_ep6 | la | mean_iou | 0.000 [-0.018, 0.017] |
| vlm_a_ep6-vlm_c_ep6 | la | r_sys_uncentered | 0.022 [-0.059, 0.098] |
| vlm_a_ep6-vlm_c_ep6 | la | r_sys_centered | 0.149 [0.044, 0.269] |
| vlm_a_ep6-vlm_c_ep6 | la | r_warp_110 | 0.093 [-0.039, 0.236] |
| vlm_a_ep6-vlm_c_ep6 | la | r_warp_090 | -0.155 [-0.309, -0.010] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | mean_iou | 0.010 [-0.009, 0.027] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | r_sys_uncentered | 0.083 [-0.020, 0.187] |
| vlm_a_ep6-vlm_c_ep6 | wall_l | r_sys_centered | 0.087 [-0.058, 0.234] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | mean_iou | 0.015 [-0.005, 0.034] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | r_sys_uncentered | 0.147 [0.046, 0.254] |
| vlm_a_ep6-vlm_c_ep6 | wall_r | r_sys_centered | 0.189 [0.015, 0.348] |
| unet_seed1-vlm_a_ep6 | lv | mean_iou | 0.083 [0.070, 0.097] |
| unet_seed1-vlm_a_ep6 | lv | r_sys_uncentered | 0.199 [0.117, 0.276] |
| unet_seed1-vlm_a_ep6 | lv | r_sys_centered | 0.283 [0.165, 0.407] |
| unet_seed1-vlm_a_ep6 | lv | r_warp_110 | 0.256 [0.153, 0.369] |
| unet_seed1-vlm_a_ep6 | lv | r_warp_090 | 0.408 [0.325, 0.492] |
| unet_seed1-vlm_a_ep6 | la | mean_iou | 0.129 [0.110, 0.150] |
| unet_seed1-vlm_a_ep6 | la | r_sys_uncentered | 0.109 [0.003, 0.217] |
| unet_seed1-vlm_a_ep6 | la | r_sys_centered | -0.015 [-0.181, 0.164] |
| unet_seed1-vlm_a_ep6 | la | r_warp_110 | 0.253 [0.115, 0.397] |
| unet_seed1-vlm_a_ep6 | la | r_warp_090 | 0.480 [0.315, 0.632] |
| unet_seed1-vlm_a_ep6 | wall_l | mean_iou | 0.159 [0.136, 0.182] |
| unet_seed1-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.132 [0.025, 0.250] |
| unet_seed1-vlm_a_ep6 | wall_l | r_sys_centered | 0.203 [0.026, 0.386] |
| unet_seed1-vlm_a_ep6 | wall_r | mean_iou | 0.140 [0.108, 0.173] |
| unet_seed1-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.344 [0.165, 0.541] |
| unet_seed1-vlm_a_ep6 | wall_r | r_sys_centered | 0.465 [0.207, 0.745] |
| unet_seed2-vlm_a_ep6 | lv | mean_iou | 0.082 [0.069, 0.095] |
| unet_seed2-vlm_a_ep6 | lv | r_sys_uncentered | 0.193 [0.112, 0.272] |
| unet_seed2-vlm_a_ep6 | lv | r_sys_centered | 0.266 [0.135, 0.400] |
| unet_seed2-vlm_a_ep6 | lv | r_warp_110 | 0.253 [0.147, 0.378] |
| unet_seed2-vlm_a_ep6 | lv | r_warp_090 | 0.408 [0.332, 0.484] |
| unet_seed2-vlm_a_ep6 | la | mean_iou | 0.125 [0.106, 0.147] |
| unet_seed2-vlm_a_ep6 | la | r_sys_uncentered | 0.105 [-0.000, 0.214] |
| unet_seed2-vlm_a_ep6 | la | r_sys_centered | -0.051 [-0.209, 0.126] |
| unet_seed2-vlm_a_ep6 | la | r_warp_110 | 0.324 [0.177, 0.458] |
| unet_seed2-vlm_a_ep6 | la | r_warp_090 | 0.482 [0.319, 0.629] |
| unet_seed2-vlm_a_ep6 | wall_l | mean_iou | 0.161 [0.136, 0.186] |
| unet_seed2-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.182 [0.084, 0.298] |
| unet_seed2-vlm_a_ep6 | wall_l | r_sys_centered | 0.248 [0.077, 0.425] |
| unet_seed2-vlm_a_ep6 | wall_r | mean_iou | 0.134 [0.103, 0.167] |
| unet_seed2-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.282 [0.092, 0.492] |
| unet_seed2-vlm_a_ep6 | wall_r | r_sys_centered | 0.342 [0.063, 0.652] |
| detector_seed1-vlm_a_ep6 | lv | mean_iou | 0.076 [0.060, 0.090] |
| detector_seed1-vlm_a_ep6 | lv | r_sys_uncentered | 0.093 [-0.019, 0.189] |
| detector_seed1-vlm_a_ep6 | lv | r_sys_centered | 0.099 [-0.094, 0.250] |
| detector_seed1-vlm_a_ep6 | lv | r_warp_110 | 0.182 [0.067, 0.306] |
| detector_seed1-vlm_a_ep6 | lv | r_warp_090 | 0.354 [0.268, 0.441] |
| detector_seed1-vlm_a_ep6 | la | mean_iou | 0.119 [0.099, 0.141] |
| detector_seed1-vlm_a_ep6 | la | r_sys_uncentered | 0.080 [-0.003, 0.173] |
| detector_seed1-vlm_a_ep6 | la | r_sys_centered | -0.060 [-0.207, 0.084] |
| detector_seed1-vlm_a_ep6 | la | r_warp_110 | 0.214 [0.065, 0.349] |
| detector_seed1-vlm_a_ep6 | la | r_warp_090 | 0.354 [0.195, 0.493] |
| detector_seed1-vlm_a_ep6 | wall_l | mean_iou | 0.132 [0.112, 0.155] |
| detector_seed1-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.124 [-0.014, 0.267] |
| detector_seed1-vlm_a_ep6 | wall_l | r_sys_centered | 0.191 [-0.017, 0.392] |
| detector_seed1-vlm_a_ep6 | wall_r | mean_iou | 0.132 [0.102, 0.161] |
| detector_seed1-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.242 [0.125, 0.347] |
| detector_seed1-vlm_a_ep6 | wall_r | r_sys_centered | 0.261 [0.091, 0.426] |
| detector_seed2-vlm_a_ep6 | lv | mean_iou | 0.081 [0.069, 0.094] |
| detector_seed2-vlm_a_ep6 | lv | r_sys_uncentered | 0.162 [0.086, 0.235] |
| detector_seed2-vlm_a_ep6 | lv | r_sys_centered | 0.230 [0.129, 0.337] |
| detector_seed2-vlm_a_ep6 | lv | r_warp_110 | 0.175 [0.054, 0.305] |
| detector_seed2-vlm_a_ep6 | lv | r_warp_090 | 0.376 [0.300, 0.453] |
| detector_seed2-vlm_a_ep6 | la | mean_iou | 0.122 [0.102, 0.144] |
| detector_seed2-vlm_a_ep6 | la | r_sys_uncentered | 0.099 [0.014, 0.189] |
| detector_seed2-vlm_a_ep6 | la | r_sys_centered | -0.027 [-0.187, 0.130] |
| detector_seed2-vlm_a_ep6 | la | r_warp_110 | 0.145 [-0.005, 0.291] |
| detector_seed2-vlm_a_ep6 | la | r_warp_090 | 0.416 [0.249, 0.563] |
| detector_seed2-vlm_a_ep6 | wall_l | mean_iou | 0.134 [0.112, 0.157] |
| detector_seed2-vlm_a_ep6 | wall_l | r_sys_uncentered | 0.111 [-0.000, 0.229] |
| detector_seed2-vlm_a_ep6 | wall_l | r_sys_centered | 0.157 [-0.016, 0.333] |
| detector_seed2-vlm_a_ep6 | wall_r | mean_iou | 0.126 [0.097, 0.154] |
| detector_seed2-vlm_a_ep6 | wall_r | r_sys_uncentered | 0.252 [0.114, 0.377] |
| detector_seed2-vlm_a_ep6 | wall_r | r_sys_centered | 0.242 [0.043, 0.429] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | lv | r_sys_centered | 0.259 [0.139, 0.385] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | la | r_sys_centered | -0.024 [-0.180, 0.145] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | wall_l | r_sys_centered | 0.234 [0.065, 0.416] |
| mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6 | wall_r | r_sys_centered | 0.385 [0.135, 0.669] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | lv | r_sys_centered | 0.155 [0.024, 0.271] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | la | r_sys_centered | -0.057 [-0.204, 0.094] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | wall_l | r_sys_centered | 0.185 [0.000, 0.370] |
| mean(detector+detector_seed1+detector_seed2)-vlm_a_ep6 | wall_r | r_sys_centered | 0.272 [0.096, 0.439] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | lv | r_sys_centered | 0.271 [0.161, 0.364] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | la | r_sys_centered | 0.083 [-0.047, 0.222] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | wall_l | r_sys_centered | 0.205 [0.046, 0.368] |
| mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)-mean(vlm_a_ep6+vlm_a_seed1_ep6) | wall_r | r_sys_centered | 0.183 [0.028, 0.351] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | lv | r_sys_centered | -0.014 [-0.119, 0.086] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | la | r_sys_centered | 0.029 [-0.036, 0.102] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | wall_l | r_sys_centered | 0.096 [-0.000, 0.194] |
| unet-mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6) | wall_r | r_sys_centered | 0.179 [-0.009, 0.404] |

GIF case rule (vlm_a_ep6): 27 candidate A4C Good views; selected ratio 0.797.
