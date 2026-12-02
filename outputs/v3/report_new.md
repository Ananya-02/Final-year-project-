# v3 final results: new tests

Made by `scripts_v3/report.py` from `outputs/v3/final_new`. 25283 images from 1592 photos, 1000 resamples of photos for the 95% intervals.

Models: v3_large (2048 bits, seeds g16_2048+v2_score_weights_s2522, g16_2048+v2_score_weights_s11, g16_2048+v2_score_weights_s77, main score head); v3_small (640 bits, seeds g8_640+v2_score_weights_s2522, g8_640+v2_score_weights_s11, g8_640+v2_score_weights_s77, main score head)


## Detection, labelled edits, thresholds: all_benign

Thresholds: every benign validation image, including the strong changes (main). 1% false alarms on validation images; none was fitted on test images.


### TPR on edits

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.895 [0.874, 0.913] | 0.918 [0.904, 0.933] | 0.863 [0.837, 0.888] | 0.897 [0.885, 0.907] |
| v3_large hash, 2048 bits | 0.472 [0.439, 0.508] | 0.270 [0.244, 0.294] | 0.560 [0.517, 0.599] | 0.415 [0.394, 0.435] |
| v3_small head, 640 bits (main score) | 0.712 [0.678, 0.743] | 0.706 [0.680, 0.731] | 0.753 [0.720, 0.784] | 0.718 [0.700, 0.736] |
| v3_small hash, 640 bits | 0.453 [0.416, 0.491] | 0.260 [0.234, 0.282] | 0.558 [0.518, 0.596] | 0.403 [0.382, 0.424] |
| v2 hash (640 bits) | 0.473 [0.433, 0.514] | 0.227 [0.200, 0.253] | 0.594 [0.549, 0.636] | 0.406 [0.383, 0.429] |
| v2 head (640 bits) | 0.462 [0.425, 0.505] | 0.225 [0.198, 0.253] | 0.590 [0.546, 0.632] | 0.400 [0.376, 0.423] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.340 [0.303, 0.378] | 0.158 [0.135, 0.182] | 0.492 [0.447, 0.532] | 0.304 [0.284, 0.324] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.336 [0.298, 0.376] | 0.273 [0.244, 0.302] | 0.476 [0.432, 0.523] | 0.342 [0.318, 0.363] |
| sharpness only (shortcut check) | 0.000 [0.000, 0.000] | 0.006 [0.001, 0.011] | 0.010 [0.002, 0.020] | 0.004 [0.002, 0.007] |
| blockhash | 0.110 [0.085, 0.135] | 0.060 [0.046, 0.076] | 0.204 [0.167, 0.241] | 0.111 [0.097, 0.124] |
| dino_cls_sign | 0.473 [0.431, 0.517] | 0.288 [0.258, 0.318] | 0.532 [0.490, 0.572] | 0.416 [0.393, 0.440] |
| dino_patch_sign | 0.115 [0.092, 0.140] | 0.053 [0.039, 0.068] | 0.256 [0.217, 0.295] | 0.121 [0.107, 0.135] |
| iscc | 0.161 [0.136, 0.190] | 0.118 [0.096, 0.141] | 0.266 [0.228, 0.302] | 0.167 [0.152, 0.183] |
| pdq | 0.045 [0.032, 0.061] | 0.025 [0.015, 0.036] | 0.106 [0.081, 0.135] | 0.050 [0.041, 0.059] |
| rhash | 0.098 [0.075, 0.122] | 0.042 [0.030, 0.057] | 0.150 [0.120, 0.181] | 0.088 [0.076, 0.100] |


### FPR on benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.011 [0.008, 0.014] | 0.012 [0.010, 0.014] | 0.011 [0.009, 0.013] | 0.012 [0.010, 0.013] |
| v3_large hash, 2048 bits | 0.017 [0.013, 0.022] | 0.007 [0.006, 0.009] | 0.014 [0.011, 0.017] | 0.011 [0.009, 0.012] |
| v3_small head, 640 bits (main score) | 0.015 [0.012, 0.019] | 0.011 [0.009, 0.012] | 0.013 [0.010, 0.015] | 0.012 [0.010, 0.013] |
| v3_small hash, 640 bits | 0.016 [0.011, 0.020] | 0.007 [0.006, 0.008] | 0.013 [0.010, 0.015] | 0.010 [0.009, 0.011] |
| v2 hash (640 bits) | 0.022 [0.015, 0.028] | 0.004 [0.003, 0.006] | 0.013 [0.010, 0.017] | 0.010 [0.008, 0.011] |
| v2 head (640 bits) | 0.025 [0.018, 0.033] | 0.003 [0.002, 0.005] | 0.014 [0.010, 0.018] | 0.010 [0.008, 0.012] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.038 [0.032, 0.044] | 0.001 [0.001, 0.002] | 0.026 [0.022, 0.030] | 0.014 [0.012, 0.015] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.022 [0.017, 0.026] | 0.004 [0.003, 0.006] | 0.021 [0.018, 0.024] | 0.012 [0.010, 0.013] |
| sharpness only (shortcut check) | 0.032 [0.026, 0.037] | 0.002 [0.002, 0.003] | 0.023 [0.019, 0.027] | 0.013 [0.011, 0.014] |
| blockhash | 0.014 [0.011, 0.018] | 0.007 [0.004, 0.010] | 0.018 [0.014, 0.022] | 0.011 [0.009, 0.013] |
| dino_cls_sign | 0.023 [0.016, 0.031] | 0.004 [0.003, 0.006] | 0.014 [0.010, 0.019] | 0.010 [0.008, 0.012] |
| dino_patch_sign | 0.018 [0.014, 0.022] | 0.001 [0.000, 0.001] | 0.012 [0.009, 0.014] | 0.007 [0.006, 0.008] |
| iscc | 0.011 [0.007, 0.014] | 0.003 [0.002, 0.004] | 0.008 [0.006, 0.011] | 0.006 [0.005, 0.007] |
| pdq | 0.019 [0.015, 0.023] | 0.002 [0.002, 0.003] | 0.019 [0.016, 0.023] | 0.010 [0.008, 0.011] |
| rhash | 0.015 [0.011, 0.019] | 0.007 [0.005, 0.010] | 0.019 [0.016, 0.022] | 0.012 [0.010, 0.014] |


### FPR on harmless AI copies

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.024 [0.015, 0.033] | 0.080 [0.069, 0.093] | 0.052 [0.041, 0.064] | 0.060 [0.053, 0.068] |
| v3_large hash, 2048 bits | 0.113 [0.092, 0.137] | 0.056 [0.046, 0.067] | 0.062 [0.049, 0.077] | 0.070 [0.062, 0.078] |
| v3_small head, 640 bits (main score) | 0.023 [0.016, 0.030] | 0.062 [0.052, 0.073] | 0.042 [0.032, 0.052] | 0.048 [0.042, 0.055] |
| v3_small hash, 640 bits | 0.136 [0.113, 0.157] | 0.064 [0.053, 0.075] | 0.082 [0.068, 0.097] | 0.084 [0.076, 0.092] |
| v2 hash (640 bits) | 0.078 [0.053, 0.104] | 0.092 [0.076, 0.110] | 0.065 [0.046, 0.085] | 0.081 [0.070, 0.092] |
| v2 head (640 bits) | 0.078 [0.054, 0.105] | 0.071 [0.056, 0.087] | 0.054 [0.037, 0.073] | 0.068 [0.056, 0.079] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.002 [0.000, 0.007] | 0.001 [0.000, 0.003] | 0.002 [0.000, 0.005] | 0.001 [0.000, 0.003] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| sharpness only (shortcut check) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| blockhash | 0.002 [0.000, 0.007] | 0.009 [0.004, 0.016] | 0.003 [0.000, 0.008] | 0.006 [0.003, 0.009] |
| dino_cls_sign | 0.027 [0.013, 0.043] | 0.012 [0.006, 0.018] | 0.008 [0.002, 0.017] | 0.014 [0.009, 0.019] |
| dino_patch_sign | 0.000 [0.000, 0.000] | 0.005 [0.002, 0.010] | 0.000 [0.000, 0.000] | 0.003 [0.001, 0.005] |
| iscc | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| pdq | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| rhash | 0.000 [0.000, 0.000] | 0.010 [0.005, 0.017] | 0.003 [0.000, 0.008] | 0.006 [0.003, 0.010] |


### AUC, edits against benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.977 [0.971, 0.983] | 0.990 [0.986, 0.993] | 0.973 [0.965, 0.981] | 0.981 [0.978, 0.985] |
| v3_large hash, 2048 bits | 0.824 [0.803, 0.844] | 0.767 [0.749, 0.785] | 0.830 [0.803, 0.854] | 0.810 [0.798, 0.821] |
| v3_small head, 640 bits (main score) | 0.913 [0.899, 0.927] | 0.921 [0.910, 0.931] | 0.900 [0.882, 0.918] | 0.916 [0.909, 0.924] |
| v3_small hash, 640 bits | 0.821 [0.800, 0.841] | 0.772 [0.756, 0.789] | 0.837 [0.810, 0.859] | 0.811 [0.799, 0.822] |
| v2 hash (640 bits) | 0.833 [0.813, 0.852] | 0.790 [0.774, 0.807] | 0.867 [0.843, 0.887] | 0.830 [0.818, 0.841] |
| v2 head (640 bits) | 0.825 [0.806, 0.844] | 0.805 [0.790, 0.822] | 0.860 [0.835, 0.880] | 0.832 [0.821, 0.843] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.855 [0.840, 0.869] | 0.855 [0.843, 0.868] | 0.874 [0.852, 0.891] | 0.867 [0.859, 0.875] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.881 [0.872, 0.891] | 0.879 [0.870, 0.887] | 0.895 [0.883, 0.907] | 0.887 [0.882, 0.893] |
| sharpness only (shortcut check) | 0.652 [0.639, 0.666] | 0.674 [0.662, 0.685] | 0.686 [0.669, 0.701] | 0.667 [0.659, 0.675] |
| blockhash | 0.781 [0.767, 0.795] | 0.719 [0.706, 0.732] | 0.785 [0.766, 0.802] | 0.763 [0.753, 0.772] |
| dino_cls_sign | 0.795 [0.773, 0.817] | 0.799 [0.781, 0.816] | 0.823 [0.796, 0.847] | 0.813 [0.800, 0.824] |
| dino_patch_sign | 0.690 [0.671, 0.708] | 0.650 [0.634, 0.666] | 0.723 [0.695, 0.748] | 0.695 [0.683, 0.707] |
| iscc | 0.843 [0.830, 0.856] | 0.838 [0.826, 0.849] | 0.861 [0.844, 0.877] | 0.849 [0.841, 0.856] |
| pdq | 0.795 [0.786, 0.804] | 0.816 [0.809, 0.823] | 0.823 [0.811, 0.834] | 0.815 [0.810, 0.820] |
| rhash | 0.770 [0.757, 0.784] | 0.716 [0.704, 0.728] | 0.787 [0.771, 0.804] | 0.758 [0.749, 0.766] |


### Paired differences (v3 minus the other method, 95% interval over photos)

'better' or 'worse' only when the interval leaves out 0. Not corrected for the number of comparisons.


| method | against | metric | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | -0.031 [-0.045, -0.016] worse | -0.089 [-0.104, -0.074] worse | -0.043 [-0.061, -0.028] worse | -0.058 [-0.066, -0.050] worse |
| v3_large hash, 2048 bits | madphash_lite | fpr | -0.021 [-0.027, -0.014] better | +0.006 [+0.004, +0.008] worse | -0.012 [-0.016, -0.008] better | -0.003 [-0.005, -0.001] better |
| v3_large hash, 2048 bits | madphash_lite | tpr | +0.132 [+0.098, +0.164] better | +0.112 [+0.086, +0.137] better | +0.068 [+0.028, +0.105] better | +0.111 [+0.093, +0.131] better |
| v3_large hash, 2048 bits | photodna_approx | auc | -0.057 [-0.074, -0.042] worse | -0.112 [-0.127, -0.097] worse | -0.064 [-0.085, -0.048] worse | -0.078 [-0.087, -0.069] worse |
| v3_large hash, 2048 bits | photodna_approx | fpr | -0.005 [-0.011, +0.002] unclear | +0.003 [+0.001, +0.005] worse | -0.007 [-0.011, -0.002] better | -0.001 [-0.003, +0.001] unclear |
| v3_large hash, 2048 bits | photodna_approx | tpr | +0.136 [+0.102, +0.168] better | -0.003 [-0.033, +0.026] unclear | +0.084 [+0.047, +0.119] better | +0.073 [+0.054, +0.094] better |
| v3_large hash, 2048 bits | sharpness | auc | +0.172 [+0.148, +0.193] better | +0.093 [+0.073, +0.112] better | +0.145 [+0.123, +0.165] better | +0.142 [+0.130, +0.154] better |
| v3_large hash, 2048 bits | sharpness | fpr | -0.014 [-0.021, -0.008] better | +0.005 [+0.003, +0.006] worse | -0.009 [-0.013, -0.005] better | -0.002 [-0.004, -0.000] better |
| v3_large hash, 2048 bits | sharpness | tpr | +0.472 [+0.439, +0.508] better | +0.264 [+0.238, +0.289] better | +0.550 [+0.507, +0.589] better | +0.411 [+0.390, +0.431] better |
| v3_large hash, 2048 bits | v2_hash | auc | -0.008 [-0.020, +0.004] unclear | -0.024 [-0.035, -0.012] worse | -0.036 [-0.048, -0.024] worse | -0.020 [-0.027, -0.013] worse |
| v3_large hash, 2048 bits | v2_hash | fpr | -0.005 [-0.011, +0.002] unclear | +0.003 [+0.001, +0.005] worse | +0.001 [-0.004, +0.005] unclear | +0.001 [-0.001, +0.003] unclear |
| v3_large hash, 2048 bits | v2_hash | tpr | -0.001 [-0.028, +0.025] unclear | +0.043 [+0.020, +0.067] better | -0.034 [-0.069, -0.000] worse | +0.008 [-0.007, +0.024] unclear |
| v3_large hash, 2048 bits | v2_head | auc | -0.001 [-0.012, +0.011] unclear | -0.039 [-0.052, -0.028] worse | -0.029 [-0.041, -0.018] worse | -0.023 [-0.029, -0.016] worse |
| v3_large hash, 2048 bits | v2_head | fpr | -0.007 [-0.015, -0.001] better | +0.004 [+0.002, +0.006] worse | +0.000 [-0.004, +0.004] unclear | +0.001 [-0.001, +0.003] unclear |
| v3_large hash, 2048 bits | v2_head | tpr | +0.010 [-0.017, +0.036] unclear | +0.045 [+0.024, +0.065] better | -0.030 [-0.056, -0.005] worse | +0.015 [-0.001, +0.030] unclear |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | +0.122 [+0.109, +0.136] better | +0.134 [+0.122, +0.146] better | +0.100 [+0.082, +0.120] better | +0.114 [+0.107, +0.122] better |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | -0.027 [-0.033, -0.021] better | +0.011 [+0.009, +0.013] worse | -0.015 [-0.019, -0.011] better | -0.002 [-0.004, -0.000] better |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | +0.555 [+0.518, +0.589] better | +0.761 [+0.734, +0.787] better | +0.371 [+0.331, +0.415] better | +0.593 [+0.574, +0.614] better |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | +0.096 [+0.088, +0.104] better | +0.111 [+0.103, +0.118] better | +0.079 [+0.068, +0.090] better | +0.094 [+0.090, +0.099] better |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | -0.011 [-0.016, -0.005] better | +0.008 [+0.006, +0.010] worse | -0.010 [-0.013, -0.006] better | -0.000 [-0.002, +0.002] unclear |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | +0.559 [+0.523, +0.593] better | +0.645 [+0.615, +0.674] better | +0.387 [+0.344, +0.429] better | +0.555 [+0.537, +0.579] better |
| v3_large head, 2048 bits (main score) | sharpness | auc | +0.325 [+0.311, +0.338] better | +0.316 [+0.305, +0.328] better | +0.288 [+0.270, +0.306] better | +0.314 [+0.306, +0.323] better |
| v3_large head, 2048 bits (main score) | sharpness | fpr | -0.021 [-0.027, -0.015] better | +0.010 [+0.008, +0.012] worse | -0.012 [-0.017, -0.008] better | -0.001 [-0.003, +0.001] unclear |
| v3_large head, 2048 bits (main score) | sharpness | tpr | +0.895 [+0.874, +0.913] better | +0.912 [+0.897, +0.928] better | +0.853 [+0.825, +0.878] better | +0.893 [+0.881, +0.903] better |
| v3_large head, 2048 bits (main score) | v2_hash | auc | +0.145 [+0.128, +0.162] better | +0.200 [+0.183, +0.216] better | +0.107 [+0.087, +0.130] better | +0.152 [+0.142, +0.162] better |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | -0.011 [-0.017, -0.004] better | +0.008 [+0.006, +0.010] worse | -0.003 [-0.007, +0.001] unclear | +0.002 [-0.000, +0.004] unclear |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | +0.422 [+0.385, +0.457] better | +0.691 [+0.666, +0.719] better | +0.269 [+0.229, +0.309] better | +0.491 [+0.469, +0.514] better |
| v3_large head, 2048 bits (main score) | v2_head | auc | +0.152 [+0.135, +0.169] better | +0.184 [+0.168, +0.200] better | +0.114 [+0.094, +0.138] better | +0.149 [+0.139, +0.160] better |
| v3_large head, 2048 bits (main score) | v2_head | fpr | -0.014 [-0.021, -0.007] better | +0.009 [+0.007, +0.011] worse | -0.003 [-0.008, +0.001] unclear | +0.002 [-0.000, +0.004] unclear |
| v3_large head, 2048 bits (main score) | v2_head | tpr | +0.433 [+0.394, +0.467] better | +0.693 [+0.666, +0.721] better | +0.273 [+0.236, +0.312] better | +0.497 [+0.476, +0.520] better |
| v3_small hash, 640 bits | madphash_lite | auc | -0.034 [-0.049, -0.019] worse | -0.083 [-0.097, -0.068] worse | -0.037 [-0.053, -0.022] worse | -0.057 [-0.066, -0.049] worse |
| v3_small hash, 640 bits | madphash_lite | fpr | -0.022 [-0.029, -0.015] better | +0.006 [+0.004, +0.007] worse | -0.013 [-0.017, -0.009] better | -0.004 [-0.006, -0.002] better |
| v3_small hash, 640 bits | madphash_lite | tpr | +0.113 [+0.079, +0.144] better | +0.102 [+0.075, +0.125] better | +0.066 [+0.027, +0.105] better | +0.099 [+0.081, +0.118] better |
| v3_small hash, 640 bits | photodna_approx | auc | -0.060 [-0.077, -0.045] worse | -0.107 [-0.120, -0.092] worse | -0.058 [-0.077, -0.042] worse | -0.077 [-0.086, -0.068] worse |
| v3_small hash, 640 bits | photodna_approx | fpr | -0.006 [-0.013, +0.001] unclear | +0.002 [+0.001, +0.004] worse | -0.008 [-0.012, -0.004] better | -0.002 [-0.004, -0.000] better |
| v3_small hash, 640 bits | photodna_approx | tpr | +0.117 [+0.080, +0.152] better | -0.013 [-0.044, +0.018] unclear | +0.082 [+0.044, +0.116] better | +0.061 [+0.041, +0.082] better |
| v3_small hash, 640 bits | sharpness | auc | +0.169 [+0.146, +0.191] better | +0.098 [+0.080, +0.117] better | +0.151 [+0.129, +0.172] better | +0.143 [+0.131, +0.155] better |
| v3_small hash, 640 bits | sharpness | fpr | -0.016 [-0.023, -0.009] better | +0.004 [+0.003, +0.006] worse | -0.011 [-0.015, -0.006] better | -0.003 [-0.005, -0.001] better |
| v3_small hash, 640 bits | sharpness | tpr | +0.453 [+0.416, +0.491] better | +0.254 [+0.229, +0.277] better | +0.548 [+0.509, +0.585] better | +0.398 [+0.378, +0.419] better |
| v3_small hash, 640 bits | v2_hash | auc | -0.012 [-0.024, +0.000] unclear | -0.018 [-0.031, -0.006] worse | -0.030 [-0.042, -0.017] worse | -0.019 [-0.027, -0.012] worse |
| v3_small hash, 640 bits | v2_hash | fpr | -0.006 [-0.012, -0.000] better | +0.003 [+0.001, +0.005] worse | -0.001 [-0.005, +0.003] unclear | +0.000 [-0.002, +0.002] unclear |
| v3_small hash, 640 bits | v2_hash | tpr | -0.020 [-0.050, +0.009] unclear | +0.033 [+0.010, +0.054] better | -0.036 [-0.068, -0.006] worse | -0.004 [-0.020, +0.012] unclear |
| v3_small hash, 640 bits | v2_head | auc | -0.004 [-0.017, +0.008] unclear | -0.033 [-0.045, -0.021] worse | -0.023 [-0.034, -0.011] worse | -0.022 [-0.029, -0.014] worse |
| v3_small hash, 640 bits | v2_head | fpr | -0.009 [-0.016, -0.002] better | +0.004 [+0.001, +0.005] worse | -0.001 [-0.006, +0.003] unclear | +0.000 [-0.002, +0.002] unclear |
| v3_small hash, 640 bits | v2_head | tpr | -0.009 [-0.038, +0.020] unclear | +0.035 [+0.013, +0.056] better | -0.032 [-0.059, -0.006] worse | +0.003 [-0.013, +0.018] unclear |
| v3_small head, 640 bits (main score) | madphash_lite | auc | +0.058 [+0.045, +0.072] better | +0.066 [+0.052, +0.079] better | +0.026 [+0.004, +0.049] better | +0.049 [+0.041, +0.058] better |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | -0.023 [-0.029, -0.017] better | +0.009 [+0.008, +0.011] worse | -0.013 [-0.018, -0.009] better | -0.002 [-0.004, -0.000] better |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | +0.372 [+0.336, +0.405] better | +0.549 [+0.521, +0.577] better | +0.261 [+0.220, +0.301] better | +0.415 [+0.396, +0.435] better |
| v3_small head, 640 bits (main score) | photodna_approx | auc | +0.032 [+0.021, +0.042] better | +0.042 [+0.032, +0.052] better | +0.005 [-0.011, +0.021] unclear | +0.029 [+0.022, +0.035] better |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | -0.007 [-0.013, -0.001] better | +0.006 [+0.004, +0.008] worse | -0.008 [-0.012, -0.004] better | +0.000 [-0.002, +0.002] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | +0.376 [+0.339, +0.410] better | +0.434 [+0.403, +0.465] better | +0.277 [+0.237, +0.318] better | +0.377 [+0.358, +0.397] better |
| v3_small head, 640 bits (main score) | sharpness | auc | +0.261 [+0.244, +0.278] better | +0.247 [+0.234, +0.262] better | +0.214 [+0.192, +0.237] better | +0.249 [+0.239, +0.259] better |
| v3_small head, 640 bits (main score) | sharpness | fpr | -0.017 [-0.023, -0.011] better | +0.008 [+0.006, +0.010] worse | -0.011 [-0.015, -0.006] better | -0.001 [-0.003, +0.001] unclear |
| v3_small head, 640 bits (main score) | sharpness | tpr | +0.712 [+0.678, +0.743] better | +0.701 [+0.675, +0.725] better | +0.743 [+0.709, +0.774] better | +0.714 [+0.697, +0.733] better |
| v3_small head, 640 bits (main score) | v2_hash | auc | +0.081 [+0.066, +0.097] better | +0.131 [+0.113, +0.147] better | +0.033 [+0.012, +0.057] better | +0.087 [+0.076, +0.097] better |
| v3_small head, 640 bits (main score) | v2_hash | fpr | -0.007 [-0.013, -0.001] better | +0.006 [+0.004, +0.008] worse | -0.001 [-0.005, +0.004] unclear | +0.002 [+0.000, +0.004] worse |
| v3_small head, 640 bits (main score) | v2_hash | tpr | +0.239 [+0.207, +0.272] better | +0.479 [+0.451, +0.508] better | +0.159 [+0.123, +0.193] better | +0.312 [+0.292, +0.333] better |
| v3_small head, 640 bits (main score) | v2_head | auc | +0.088 [+0.074, +0.104] better | +0.116 [+0.099, +0.132] better | +0.040 [+0.019, +0.064] better | +0.084 [+0.074, +0.094] better |
| v3_small head, 640 bits (main score) | v2_head | fpr | -0.010 [-0.018, -0.003] better | +0.007 [+0.005, +0.009] worse | -0.001 [-0.006, +0.003] unclear | +0.002 [-0.000, +0.004] unclear |
| v3_small head, 640 bits (main score) | v2_head | tpr | +0.250 [+0.216, +0.282] better | +0.482 [+0.454, +0.510] better | +0.163 [+0.129, +0.197] better | +0.318 [+0.300, +0.339] better |


Number of data sets (all_sets left out) with each verdict:

| method | against | metric | better | unclear | worse |
|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | madphash_lite | fpr | 2 | 0 | 1 |
| v3_large hash, 2048 bits | madphash_lite | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | photodna_approx | fpr | 1 | 1 | 1 |
| v3_large hash, 2048 bits | photodna_approx | tpr | 2 | 1 | 0 |
| v3_large hash, 2048 bits | sharpness | auc | 3 | 0 | 0 |
| v3_large hash, 2048 bits | sharpness | fpr | 2 | 0 | 1 |
| v3_large hash, 2048 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | v2_hash | auc | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_hash | fpr | 0 | 2 | 1 |
| v3_large hash, 2048 bits | v2_hash | tpr | 1 | 1 | 1 |
| v3_large hash, 2048 bits | v2_head | auc | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_head | fpr | 1 | 1 | 1 |
| v3_large hash, 2048 bits | v2_head | tpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | v2_head | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | madphash_lite | fpr | 2 | 0 | 1 |
| v3_small hash, 640 bits | madphash_lite | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | photodna_approx | fpr | 1 | 1 | 1 |
| v3_small hash, 640 bits | photodna_approx | tpr | 2 | 1 | 0 |
| v3_small hash, 640 bits | sharpness | auc | 3 | 0 | 0 |
| v3_small hash, 640 bits | sharpness | fpr | 2 | 0 | 1 |
| v3_small hash, 640 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | v2_hash | auc | 0 | 1 | 2 |
| v3_small hash, 640 bits | v2_hash | fpr | 1 | 1 | 1 |
| v3_small hash, 640 bits | v2_hash | tpr | 1 | 1 | 1 |
| v3_small hash, 640 bits | v2_head | auc | 0 | 1 | 2 |
| v3_small hash, 640 bits | v2_head | fpr | 1 | 1 | 1 |
| v3_small hash, 640 bits | v2_head | tpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | madphash_lite | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | 2 | 0 | 1 |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | photodna_approx | auc | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | 2 | 0 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | fpr | 2 | 0 | 1 |
| v3_small head, 640 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | fpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_head | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | v2_head | tpr | 3 | 0 | 0 |


## Detection, labelled edits, thresholds: standard

Thresholds: only the kinds of benign image that v2 used, in the fit and in the test. 1% false alarms on validation images; none was fitted on test images.


### TPR on edits

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.903 [0.882, 0.921] | 0.924 [0.910, 0.938] | 0.873 [0.848, 0.897] | 0.905 [0.893, 0.914] |
| v3_large hash, 2048 bits | 0.616 [0.580, 0.650] | 0.417 [0.387, 0.445] | 0.670 [0.629, 0.708] | 0.553 [0.531, 0.574] |
| v3_small head, 640 bits (main score) | 0.736 [0.704, 0.765] | 0.737 [0.713, 0.760] | 0.769 [0.738, 0.800] | 0.743 [0.727, 0.761] |
| v3_small hash, 640 bits | 0.590 [0.554, 0.627] | 0.388 [0.362, 0.415] | 0.659 [0.619, 0.697] | 0.529 [0.509, 0.549] |
| v2 hash (640 bits) | 0.526 [0.487, 0.567] | 0.278 [0.249, 0.307] | 0.630 [0.583, 0.672] | 0.455 [0.431, 0.479] |
| v2 head (640 bits) | 0.522 [0.485, 0.562] | 0.280 [0.251, 0.311] | 0.630 [0.584, 0.671] | 0.454 [0.430, 0.477] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.807 [0.779, 0.834] | 0.645 [0.613, 0.674] | 0.802 [0.761, 0.834] | 0.745 [0.726, 0.764] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.502 [0.466, 0.544] | 0.402 [0.370, 0.434] | 0.588 [0.541, 0.632] | 0.483 [0.458, 0.506] |
| sharpness only (shortcut check) | 0.019 [0.010, 0.029] | 0.047 [0.032, 0.060] | 0.106 [0.078, 0.133] | 0.048 [0.039, 0.057] |
| blockhash | 0.179 [0.148, 0.210] | 0.091 [0.072, 0.108] | 0.290 [0.250, 0.331] | 0.169 [0.153, 0.187] |
| dino_cls_sign | 0.538 [0.499, 0.581] | 0.353 [0.323, 0.385] | 0.590 [0.547, 0.631] | 0.480 [0.456, 0.502] |
| dino_patch_sign | 0.219 [0.187, 0.252] | 0.116 [0.095, 0.137] | 0.364 [0.321, 0.404] | 0.211 [0.193, 0.228] |
| iscc | 0.270 [0.237, 0.310] | 0.239 [0.211, 0.268] | 0.384 [0.337, 0.427] | 0.282 [0.263, 0.302] |
| pdq | 0.174 [0.148, 0.203] | 0.143 [0.120, 0.166] | 0.294 [0.253, 0.331] | 0.187 [0.171, 0.204] |
| rhash | 0.152 [0.122, 0.182] | 0.067 [0.050, 0.084] | 0.244 [0.206, 0.283] | 0.139 [0.124, 0.156] |


### FPR on benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.008 [0.006, 0.011] | 0.009 [0.008, 0.011] | 0.008 [0.006, 0.010] | 0.009 [0.008, 0.010] |
| v3_large hash, 2048 bits | 0.011 [0.007, 0.015] | 0.008 [0.006, 0.010] | 0.010 [0.007, 0.013] | 0.009 [0.008, 0.011] |
| v3_small head, 640 bits (main score) | 0.009 [0.006, 0.011] | 0.008 [0.007, 0.010] | 0.008 [0.006, 0.010] | 0.008 [0.007, 0.010] |
| v3_small hash, 640 bits | 0.011 [0.008, 0.015] | 0.006 [0.005, 0.008] | 0.013 [0.009, 0.016] | 0.009 [0.008, 0.011] |
| v2 hash (640 bits) | 0.015 [0.010, 0.022] | 0.005 [0.003, 0.007] | 0.005 [0.003, 0.007] | 0.006 [0.005, 0.008] |
| v2 head (640 bits) | 0.017 [0.011, 0.023] | 0.004 [0.002, 0.005] | 0.008 [0.005, 0.011] | 0.007 [0.005, 0.009] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.028 [0.021, 0.037] | 0.006 [0.004, 0.008] | 0.016 [0.012, 0.020] | 0.012 [0.010, 0.014] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.018 [0.013, 0.025] | 0.002 [0.001, 0.003] | 0.018 [0.014, 0.022] | 0.009 [0.008, 0.011] |
| sharpness only (shortcut check) | 0.023 [0.017, 0.030] | 0.000 [0.000, 0.000] | 0.013 [0.010, 0.018] | 0.007 [0.006, 0.009] |
| blockhash | 0.013 [0.008, 0.018] | 0.007 [0.004, 0.011] | 0.015 [0.011, 0.019] | 0.010 [0.008, 0.013] |
| dino_cls_sign | 0.015 [0.009, 0.021] | 0.003 [0.002, 0.004] | 0.008 [0.005, 0.012] | 0.006 [0.005, 0.008] |
| dino_patch_sign | 0.021 [0.014, 0.027] | 0.001 [0.000, 0.002] | 0.011 [0.007, 0.014] | 0.007 [0.005, 0.008] |
| iscc | 0.007 [0.003, 0.011] | 0.002 [0.000, 0.003] | 0.005 [0.003, 0.008] | 0.004 [0.002, 0.005] |
| pdq | 0.028 [0.021, 0.035] | 0.003 [0.001, 0.004] | 0.028 [0.023, 0.033] | 0.014 [0.011, 0.016] |
| rhash | 0.009 [0.005, 0.013] | 0.005 [0.003, 0.009] | 0.013 [0.009, 0.017] | 0.008 [0.006, 0.010] |


### FPR on harmless AI copies

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.030 [0.019, 0.041] | 0.091 [0.079, 0.105] | 0.062 [0.050, 0.076] | 0.070 [0.062, 0.078] |
| v3_large hash, 2048 bits | 0.363 [0.337, 0.389] | 0.212 [0.194, 0.232] | 0.226 [0.201, 0.251] | 0.247 [0.234, 0.262] |
| v3_small head, 640 bits (main score) | 0.034 [0.024, 0.044] | 0.078 [0.067, 0.090] | 0.061 [0.049, 0.074] | 0.064 [0.057, 0.071] |
| v3_small hash, 640 bits | 0.347 [0.320, 0.377] | 0.194 [0.176, 0.214] | 0.201 [0.177, 0.229] | 0.228 [0.214, 0.241] |
| v2 hash (640 bits) | 0.122 [0.090, 0.155] | 0.122 [0.104, 0.142] | 0.094 [0.073, 0.118] | 0.114 [0.101, 0.127] |
| v2 head (640 bits) | 0.122 [0.090, 0.154] | 0.103 [0.085, 0.122] | 0.080 [0.059, 0.102] | 0.100 [0.088, 0.113] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.622 [0.571, 0.670] | 0.202 [0.180, 0.224] | 0.352 [0.312, 0.395] | 0.333 [0.313, 0.353] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.000 [0.000, 0.000] | 0.002 [0.000, 0.005] | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.002] |
| sharpness only (shortcut check) | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| blockhash | 0.002 [0.000, 0.007] | 0.011 [0.005, 0.018] | 0.003 [0.000, 0.008] | 0.007 [0.004, 0.010] |
| dino_cls_sign | 0.047 [0.029, 0.068] | 0.027 [0.018, 0.037] | 0.028 [0.015, 0.042] | 0.031 [0.025, 0.039] |
| dino_patch_sign | 0.004 [0.000, 0.011] | 0.017 [0.010, 0.026] | 0.006 [0.001, 0.014] | 0.011 [0.007, 0.016] |
| iscc | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| pdq | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| rhash | 0.002 [0.000, 0.007] | 0.015 [0.008, 0.023] | 0.003 [0.000, 0.008] | 0.009 [0.005, 0.013] |


### AUC, edits against benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.979 [0.972, 0.984] | 0.991 [0.988, 0.994] | 0.975 [0.966, 0.982] | 0.983 [0.980, 0.986] |
| v3_large hash, 2048 bits | 0.884 [0.867, 0.900] | 0.839 [0.824, 0.856] | 0.874 [0.849, 0.894] | 0.869 [0.859, 0.879] |
| v3_small head, 640 bits (main score) | 0.922 [0.908, 0.935] | 0.926 [0.916, 0.937] | 0.905 [0.887, 0.923] | 0.922 [0.915, 0.930] |
| v3_small hash, 640 bits | 0.874 [0.856, 0.891] | 0.841 [0.827, 0.856] | 0.877 [0.855, 0.897] | 0.866 [0.856, 0.875] |
| v2 hash (640 bits) | 0.884 [0.867, 0.899] | 0.848 [0.833, 0.862] | 0.902 [0.882, 0.919] | 0.878 [0.869, 0.887] |
| v2 head (640 bits) | 0.880 [0.865, 0.895] | 0.868 [0.855, 0.881] | 0.900 [0.880, 0.916] | 0.885 [0.876, 0.893] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.956 [0.946, 0.964] | 0.952 [0.944, 0.960] | 0.948 [0.932, 0.961] | 0.955 [0.949, 0.959] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.921 [0.913, 0.929] | 0.917 [0.910, 0.923] | 0.923 [0.912, 0.933] | 0.922 [0.918, 0.927] |
| sharpness only (shortcut check) | 0.763 [0.750, 0.776] | 0.781 [0.768, 0.792] | 0.793 [0.776, 0.809] | 0.776 [0.767, 0.784] |
| blockhash | 0.826 [0.814, 0.840] | 0.761 [0.748, 0.775] | 0.824 [0.806, 0.841] | 0.805 [0.796, 0.813] |
| dino_cls_sign | 0.858 [0.840, 0.876] | 0.871 [0.858, 0.884] | 0.876 [0.854, 0.895] | 0.876 [0.866, 0.885] |
| dino_patch_sign | 0.802 [0.788, 0.817] | 0.763 [0.750, 0.776] | 0.805 [0.781, 0.827] | 0.796 [0.787, 0.805] |
| iscc | 0.882 [0.870, 0.895] | 0.874 [0.862, 0.884] | 0.894 [0.878, 0.908] | 0.885 [0.877, 0.892] |
| pdq | 0.852 [0.844, 0.861] | 0.869 [0.862, 0.876] | 0.875 [0.863, 0.885] | 0.868 [0.863, 0.873] |
| rhash | 0.821 [0.808, 0.833] | 0.764 [0.751, 0.776] | 0.831 [0.815, 0.846] | 0.805 [0.796, 0.812] |


### Paired differences (v3 minus the other method, 95% interval over photos)

'better' or 'worse' only when the interval leaves out 0. Not corrected for the number of comparisons.


| method | against | metric | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | -0.072 [-0.085, -0.059] worse | -0.113 [-0.126, -0.099] worse | -0.074 [-0.091, -0.059] worse | -0.085 [-0.093, -0.078] worse |
| v3_large hash, 2048 bits | madphash_lite | fpr | -0.017 [-0.027, -0.008] better | +0.002 [-0.001, +0.005] unclear | -0.006 [-0.010, -0.000] better | -0.003 [-0.006, -0.001] better |
| v3_large hash, 2048 bits | madphash_lite | tpr | -0.191 [-0.222, -0.160] worse | -0.228 [-0.260, -0.198] worse | -0.132 [-0.161, -0.100] worse | -0.192 [-0.210, -0.176] worse |
| v3_large hash, 2048 bits | photodna_approx | auc | -0.037 [-0.052, -0.026] worse | -0.077 [-0.090, -0.065] worse | -0.049 [-0.068, -0.034] worse | -0.053 [-0.061, -0.046] worse |
| v3_large hash, 2048 bits | photodna_approx | fpr | -0.007 [-0.015, -0.000] better | +0.006 [+0.004, +0.008] worse | -0.008 [-0.013, -0.003] better | -0.000 [-0.002, +0.002] unclear |
| v3_large hash, 2048 bits | photodna_approx | tpr | +0.114 [+0.080, +0.146] better | +0.015 [-0.015, +0.044] unclear | +0.082 [+0.051, +0.111] better | +0.070 [+0.051, +0.090] better |
| v3_large hash, 2048 bits | sharpness | auc | +0.121 [+0.101, +0.139] better | +0.059 [+0.041, +0.077] better | +0.080 [+0.060, +0.099] better | +0.093 [+0.082, +0.104] better |
| v3_large hash, 2048 bits | sharpness | fpr | -0.012 [-0.020, -0.005] better | +0.008 [+0.006, +0.010] worse | -0.003 [-0.008, +0.002] unclear | +0.001 [-0.001, +0.004] unclear |
| v3_large hash, 2048 bits | sharpness | tpr | +0.597 [+0.559, +0.632] better | +0.370 [+0.342, +0.399] better | +0.564 [+0.517, +0.609] better | +0.505 [+0.484, +0.527] better |
| v3_large hash, 2048 bits | v2_hash | auc | +0.000 [-0.011, +0.011] unclear | -0.008 [-0.020, +0.003] unclear | -0.029 [-0.041, -0.016] worse | -0.008 [-0.015, -0.002] worse |
| v3_large hash, 2048 bits | v2_hash | fpr | -0.005 [-0.011, +0.002] unclear | +0.003 [+0.000, +0.006] worse | +0.005 [+0.001, +0.009] worse | +0.003 [+0.000, +0.005] worse |
| v3_large hash, 2048 bits | v2_hash | tpr | +0.090 [+0.060, +0.118] better | +0.139 [+0.113, +0.165] better | +0.040 [+0.012, +0.069] better | +0.098 [+0.081, +0.114] better |
| v3_large hash, 2048 bits | v2_head | auc | +0.004 [-0.007, +0.014] unclear | -0.029 [-0.040, -0.018] worse | -0.026 [-0.037, -0.014] worse | -0.016 [-0.022, -0.009] worse |
| v3_large hash, 2048 bits | v2_head | fpr | -0.006 [-0.013, +0.001] unclear | +0.004 [+0.002, +0.006] worse | +0.002 [-0.002, +0.006] unclear | +0.002 [-0.000, +0.004] unclear |
| v3_large hash, 2048 bits | v2_head | tpr | +0.094 [+0.065, +0.121] better | +0.137 [+0.112, +0.161] better | +0.040 [+0.015, +0.066] better | +0.099 [+0.082, +0.114] better |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | +0.023 [+0.015, +0.032] better | +0.039 [+0.031, +0.047] better | +0.027 [+0.012, +0.044] better | +0.028 [+0.023, +0.034] better |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | -0.020 [-0.028, -0.012] better | +0.003 [+0.000, +0.006] worse | -0.008 [-0.012, -0.003] better | -0.004 [-0.006, -0.001] better |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | +0.096 [+0.072, +0.123] better | +0.279 [+0.251, +0.310] better | +0.071 [+0.039, +0.106] better | +0.159 [+0.142, +0.178] better |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | +0.057 [+0.050, +0.064] better | +0.074 [+0.068, +0.080] better | +0.052 [+0.042, +0.062] better | +0.061 [+0.056, +0.065] better |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | -0.010 [-0.016, -0.004] better | +0.007 [+0.005, +0.009] worse | -0.010 [-0.015, -0.005] better | -0.000 [-0.003, +0.002] unclear |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | +0.401 [+0.365, +0.434] better | +0.522 [+0.491, +0.553] better | +0.285 [+0.246, +0.325] better | +0.422 [+0.402, +0.444] better |
| v3_large head, 2048 bits (main score) | sharpness | auc | +0.216 [+0.202, +0.229] better | +0.210 [+0.198, +0.223] better | +0.182 [+0.164, +0.200] better | +0.207 [+0.199, +0.216] better |
| v3_large head, 2048 bits (main score) | sharpness | fpr | -0.014 [-0.022, -0.008] better | +0.009 [+0.007, +0.011] worse | -0.006 [-0.010, -0.001] better | +0.001 [-0.001, +0.003] unclear |
| v3_large head, 2048 bits (main score) | sharpness | tpr | +0.884 [+0.861, +0.905] better | +0.877 [+0.858, +0.896] better | +0.767 [+0.731, +0.804] better | +0.857 [+0.844, +0.870] better |
| v3_large head, 2048 bits (main score) | v2_hash | auc | +0.095 [+0.081, +0.109] better | +0.143 [+0.129, +0.158] better | +0.073 [+0.056, +0.092] better | +0.105 [+0.097, +0.114] better |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | -0.007 [-0.013, -0.001] better | +0.005 [+0.002, +0.007] worse | +0.003 [-0.000, +0.006] unclear | +0.002 [+0.000, +0.004] worse |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | +0.377 [+0.342, +0.411] better | +0.646 [+0.619, +0.676] better | +0.243 [+0.204, +0.286] better | +0.449 [+0.428, +0.472] better |
| v3_large head, 2048 bits (main score) | v2_head | auc | +0.098 [+0.085, +0.112] better | +0.123 [+0.110, +0.136] better | +0.075 [+0.059, +0.095] better | +0.098 [+0.090, +0.106] better |
| v3_large head, 2048 bits (main score) | v2_head | fpr | -0.008 [-0.015, -0.002] better | +0.005 [+0.003, +0.008] worse | -0.000 [-0.004, +0.003] unclear | +0.002 [-0.000, +0.004] unclear |
| v3_large head, 2048 bits (main score) | v2_head | tpr | +0.381 [+0.345, +0.415] better | +0.644 [+0.614, +0.672] better | +0.243 [+0.206, +0.282] better | +0.450 [+0.429, +0.473] better |
| v3_small hash, 640 bits | madphash_lite | auc | -0.082 [-0.096, -0.067] worse | -0.111 [-0.124, -0.098] worse | -0.071 [-0.087, -0.056] worse | -0.088 [-0.097, -0.080] worse |
| v3_small hash, 640 bits | madphash_lite | fpr | -0.017 [-0.026, -0.008] better | +0.000 [-0.003, +0.003] unclear | -0.003 [-0.008, +0.003] unclear | -0.003 [-0.006, -0.001] better |
| v3_small hash, 640 bits | madphash_lite | tpr | -0.217 [-0.250, -0.185] worse | -0.257 [-0.288, -0.225] worse | -0.143 [-0.171, -0.108] worse | -0.216 [-0.235, -0.198] worse |
| v3_small hash, 640 bits | photodna_approx | auc | -0.047 [-0.061, -0.034] worse | -0.075 [-0.087, -0.063] worse | -0.046 [-0.063, -0.031] worse | -0.056 [-0.064, -0.049] worse |
| v3_small hash, 640 bits | photodna_approx | fpr | -0.007 [-0.014, -0.000] better | +0.004 [+0.002, +0.006] worse | -0.005 [-0.011, -0.000] better | -0.000 [-0.002, +0.002] unclear |
| v3_small hash, 640 bits | photodna_approx | tpr | +0.088 [+0.053, +0.121] better | -0.014 [-0.043, +0.019] unclear | +0.071 [+0.041, +0.100] better | +0.046 [+0.027, +0.067] better |
| v3_small hash, 640 bits | sharpness | auc | +0.111 [+0.091, +0.130] better | +0.060 [+0.043, +0.078] better | +0.084 [+0.064, +0.102] better | +0.090 [+0.079, +0.101] better |
| v3_small hash, 640 bits | sharpness | fpr | -0.012 [-0.020, -0.004] better | +0.006 [+0.005, +0.008] worse | -0.001 [-0.006, +0.005] unclear | +0.002 [-0.001, +0.004] unclear |
| v3_small hash, 640 bits | sharpness | tpr | +0.571 [+0.533, +0.607] better | +0.341 [+0.312, +0.369] better | +0.553 [+0.508, +0.598] better | +0.481 [+0.460, +0.504] better |
| v3_small hash, 640 bits | v2_hash | auc | -0.009 [-0.021, +0.001] unclear | -0.007 [-0.018, +0.004] unclear | -0.025 [-0.036, -0.013] worse | -0.012 [-0.018, -0.005] worse |
| v3_small hash, 640 bits | v2_hash | fpr | -0.004 [-0.011, +0.002] unclear | +0.002 [-0.000, +0.004] unclear | +0.008 [+0.004, +0.012] worse | +0.003 [+0.001, +0.005] worse |
| v3_small hash, 640 bits | v2_hash | tpr | +0.064 [+0.033, +0.094] better | +0.110 [+0.085, +0.134] better | +0.029 [-0.000, +0.059] unclear | +0.074 [+0.057, +0.091] better |
| v3_small hash, 640 bits | v2_head | auc | -0.006 [-0.017, +0.004] unclear | -0.027 [-0.037, -0.016] worse | -0.022 [-0.033, -0.011] worse | -0.019 [-0.025, -0.012] worse |
| v3_small hash, 640 bits | v2_head | fpr | -0.006 [-0.013, +0.001] unclear | +0.003 [+0.001, +0.005] worse | +0.005 [+0.000, +0.009] worse | +0.002 [-0.000, +0.004] unclear |
| v3_small hash, 640 bits | v2_head | tpr | +0.068 [+0.039, +0.097] better | +0.108 [+0.083, +0.133] better | +0.029 [+0.005, +0.055] better | +0.075 [+0.058, +0.092] better |
| v3_small head, 640 bits (main score) | madphash_lite | auc | -0.033 [-0.047, -0.021] worse | -0.026 [-0.037, -0.015] worse | -0.043 [-0.063, -0.020] worse | -0.032 [-0.040, -0.024] worse |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | -0.019 [-0.028, -0.012] better | +0.002 [-0.000, +0.005] unclear | -0.007 [-0.012, -0.003] better | -0.004 [-0.006, -0.002] better |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | -0.071 [-0.100, -0.040] worse | +0.092 [+0.061, +0.122] better | -0.033 [-0.065, +0.003] unclear | -0.002 [-0.020, +0.016] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | auc | +0.001 [-0.009, +0.011] unclear | +0.010 [+0.000, +0.019] better | -0.018 [-0.033, -0.003] worse | +0.000 [-0.007, +0.006] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | -0.009 [-0.016, -0.003] better | +0.006 [+0.005, +0.008] worse | -0.010 [-0.015, -0.005] better | -0.001 [-0.003, +0.001] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | +0.234 [+0.200, +0.268] better | +0.334 [+0.304, +0.366] better | +0.181 [+0.146, +0.215] better | +0.261 [+0.241, +0.281] better |
| v3_small head, 640 bits (main score) | sharpness | auc | +0.160 [+0.142, +0.176] better | +0.145 [+0.131, +0.161] better | +0.112 [+0.089, +0.135] better | +0.146 [+0.137, +0.157] better |
| v3_small head, 640 bits (main score) | sharpness | fpr | -0.014 [-0.021, -0.007] better | +0.008 [+0.007, +0.010] worse | -0.005 [-0.010, -0.001] better | +0.001 [-0.001, +0.003] unclear |
| v3_small head, 640 bits (main score) | sharpness | tpr | +0.717 [+0.685, +0.748] better | +0.690 [+0.664, +0.715] better | +0.663 [+0.624, +0.703] better | +0.696 [+0.678, +0.714] better |
| v3_small head, 640 bits (main score) | v2_hash | auc | +0.039 [+0.026, +0.053] better | +0.079 [+0.063, +0.093] better | +0.003 [-0.017, +0.025] unclear | +0.045 [+0.035, +0.054] better |
| v3_small head, 640 bits (main score) | v2_hash | fpr | -0.006 [-0.013, -0.001] better | +0.004 [+0.002, +0.006] worse | +0.003 [+0.000, +0.006] worse | +0.002 [+0.000, +0.004] worse |
| v3_small head, 640 bits (main score) | v2_hash | tpr | +0.210 [+0.179, +0.241] better | +0.458 [+0.429, +0.489] better | +0.139 [+0.103, +0.175] better | +0.288 [+0.268, +0.308] better |
| v3_small head, 640 bits (main score) | v2_head | auc | +0.042 [+0.029, +0.055] better | +0.058 [+0.044, +0.073] better | +0.005 [-0.014, +0.028] unclear | +0.037 [+0.028, +0.047] better |
| v3_small head, 640 bits (main score) | v2_head | fpr | -0.008 [-0.015, -0.002] better | +0.005 [+0.002, +0.007] worse | +0.000 [-0.004, +0.004] unclear | +0.001 [-0.001, +0.003] unclear |
| v3_small head, 640 bits (main score) | v2_head | tpr | +0.214 [+0.183, +0.246] better | +0.456 [+0.428, +0.486] better | +0.139 [+0.106, +0.176] better | +0.289 [+0.269, +0.309] better |


Number of data sets (all_sets left out) with each verdict:

| method | against | metric | better | unclear | worse |
|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | madphash_lite | fpr | 2 | 1 | 0 |
| v3_large hash, 2048 bits | madphash_lite | tpr | 0 | 0 | 3 |
| v3_large hash, 2048 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | photodna_approx | fpr | 2 | 0 | 1 |
| v3_large hash, 2048 bits | photodna_approx | tpr | 2 | 1 | 0 |
| v3_large hash, 2048 bits | sharpness | auc | 3 | 0 | 0 |
| v3_large hash, 2048 bits | sharpness | fpr | 1 | 1 | 1 |
| v3_large hash, 2048 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | v2_hash | auc | 0 | 2 | 1 |
| v3_large hash, 2048 bits | v2_hash | fpr | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_hash | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | v2_head | auc | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_head | fpr | 0 | 2 | 1 |
| v3_large hash, 2048 bits | v2_head | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | v2_head | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | madphash_lite | fpr | 1 | 2 | 0 |
| v3_small hash, 640 bits | madphash_lite | tpr | 0 | 0 | 3 |
| v3_small hash, 640 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | photodna_approx | fpr | 2 | 0 | 1 |
| v3_small hash, 640 bits | photodna_approx | tpr | 2 | 1 | 0 |
| v3_small hash, 640 bits | sharpness | auc | 3 | 0 | 0 |
| v3_small hash, 640 bits | sharpness | fpr | 1 | 1 | 1 |
| v3_small hash, 640 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | v2_hash | auc | 0 | 2 | 1 |
| v3_small hash, 640 bits | v2_hash | fpr | 0 | 2 | 1 |
| v3_small hash, 640 bits | v2_hash | tpr | 2 | 1 | 0 |
| v3_small hash, 640 bits | v2_head | auc | 0 | 1 | 2 |
| v3_small hash, 640 bits | v2_head | fpr | 0 | 1 | 2 |
| v3_small hash, 640 bits | v2_head | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | madphash_lite | auc | 0 | 0 | 3 |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | auc | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | 2 | 0 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | fpr | 2 | 0 | 1 |
| v3_small head, 640 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | auc | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | fpr | 1 | 0 | 2 |
| v3_small head, 640 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_head | auc | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | v2_head | tpr | 3 | 0 | 0 |


## Detection, labelled edits, thresholds: v2_original

Thresholds: v2 and the baselines at their own v2 thresholds, v3 at its standard thresholds. 1% false alarms on validation images; none was fitted on test images.


### TPR on edits

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.903 [0.882, 0.921] | 0.924 [0.910, 0.938] | 0.873 [0.848, 0.897] | 0.905 [0.893, 0.914] |
| v3_large hash, 2048 bits | 0.616 [0.580, 0.650] | 0.417 [0.387, 0.445] | 0.670 [0.629, 0.708] | 0.553 [0.531, 0.574] |
| v3_small head, 640 bits (main score) | 0.736 [0.704, 0.765] | 0.737 [0.713, 0.760] | 0.769 [0.738, 0.800] | 0.743 [0.727, 0.761] |
| v3_small hash, 640 bits | 0.590 [0.554, 0.627] | 0.388 [0.362, 0.415] | 0.659 [0.619, 0.697] | 0.529 [0.509, 0.549] |
| v2 hash (640 bits) | 0.520 [0.481, 0.561] | 0.276 [0.247, 0.303] | 0.630 [0.583, 0.672] | 0.452 [0.428, 0.475] |
| v2 head (640 bits) | 0.529 [0.492, 0.568] | 0.301 [0.272, 0.331] | 0.638 [0.593, 0.677] | 0.466 [0.443, 0.489] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.801 [0.772, 0.828] | 0.644 [0.612, 0.673] | 0.800 [0.760, 0.832] | 0.742 [0.722, 0.761] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.464 [0.428, 0.506] | 0.372 [0.340, 0.404] | 0.566 [0.519, 0.613] | 0.451 [0.427, 0.474] |
| sharpness only (shortcut check) | 0.010 [0.004, 0.017] | 0.044 [0.030, 0.057] | 0.090 [0.064, 0.115] | 0.039 [0.031, 0.047] |
| blockhash | 0.168 [0.136, 0.198] | 0.082 [0.064, 0.099] | 0.280 [0.239, 0.321] | 0.159 [0.144, 0.175] |
| dino_cls_sign | 0.530 [0.488, 0.573] | 0.347 [0.317, 0.379] | 0.582 [0.540, 0.624] | 0.473 [0.449, 0.496] |
| dino_patch_sign | 0.196 [0.165, 0.228] | 0.103 [0.083, 0.122] | 0.336 [0.294, 0.376] | 0.190 [0.172, 0.208] |
| iscc | 0.270 [0.237, 0.310] | 0.239 [0.211, 0.268] | 0.384 [0.337, 0.427] | 0.282 [0.263, 0.302] |
| pdq | 0.118 [0.094, 0.145] | 0.091 [0.073, 0.109] | 0.252 [0.214, 0.292] | 0.136 [0.121, 0.150] |
| rhash | 0.139 [0.111, 0.168] | 0.058 [0.042, 0.074] | 0.230 [0.194, 0.269] | 0.128 [0.113, 0.143] |


### FPR on benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.008 [0.006, 0.011] | 0.009 [0.008, 0.011] | 0.008 [0.006, 0.010] | 0.009 [0.008, 0.010] |
| v3_large hash, 2048 bits | 0.011 [0.007, 0.015] | 0.008 [0.006, 0.010] | 0.010 [0.007, 0.013] | 0.009 [0.008, 0.011] |
| v3_small head, 640 bits (main score) | 0.009 [0.006, 0.011] | 0.008 [0.007, 0.010] | 0.008 [0.006, 0.010] | 0.008 [0.007, 0.010] |
| v3_small hash, 640 bits | 0.011 [0.008, 0.015] | 0.006 [0.005, 0.008] | 0.013 [0.009, 0.016] | 0.009 [0.008, 0.011] |
| v2 hash (640 bits) | 0.015 [0.009, 0.022] | 0.004 [0.003, 0.006] | 0.004 [0.002, 0.006] | 0.006 [0.004, 0.007] |
| v2 head (640 bits) | 0.020 [0.014, 0.027] | 0.005 [0.003, 0.007] | 0.009 [0.006, 0.013] | 0.009 [0.007, 0.010] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.027 [0.019, 0.035] | 0.006 [0.004, 0.008] | 0.015 [0.011, 0.019] | 0.012 [0.010, 0.014] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.009 [0.005, 0.013] | 0.001 [0.001, 0.003] | 0.012 [0.009, 0.016] | 0.006 [0.004, 0.007] |
| sharpness only (shortcut check) | 0.012 [0.007, 0.017] | 0.000 [0.000, 0.000] | 0.007 [0.004, 0.011] | 0.004 [0.003, 0.005] |
| blockhash | 0.009 [0.005, 0.013] | 0.005 [0.003, 0.009] | 0.012 [0.009, 0.016] | 0.008 [0.006, 0.010] |
| dino_cls_sign | 0.014 [0.009, 0.021] | 0.002 [0.001, 0.003] | 0.007 [0.004, 0.010] | 0.005 [0.004, 0.007] |
| dino_patch_sign | 0.010 [0.006, 0.015] | 0.000 [0.000, 0.001] | 0.005 [0.003, 0.008] | 0.003 [0.002, 0.004] |
| iscc | 0.007 [0.003, 0.011] | 0.002 [0.000, 0.003] | 0.005 [0.003, 0.008] | 0.004 [0.002, 0.005] |
| pdq | 0.011 [0.006, 0.016] | 0.001 [0.000, 0.001] | 0.009 [0.006, 0.012] | 0.004 [0.003, 0.006] |
| rhash | 0.005 [0.002, 0.009] | 0.004 [0.002, 0.007] | 0.009 [0.006, 0.012] | 0.005 [0.004, 0.007] |


### FPR on harmless AI copies

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.030 [0.019, 0.041] | 0.091 [0.079, 0.105] | 0.062 [0.050, 0.076] | 0.070 [0.062, 0.078] |
| v3_large hash, 2048 bits | 0.363 [0.337, 0.389] | 0.212 [0.194, 0.232] | 0.226 [0.201, 0.251] | 0.247 [0.234, 0.262] |
| v3_small head, 640 bits (main score) | 0.034 [0.024, 0.044] | 0.078 [0.067, 0.090] | 0.061 [0.049, 0.074] | 0.064 [0.057, 0.071] |
| v3_small hash, 640 bits | 0.347 [0.320, 0.377] | 0.194 [0.176, 0.214] | 0.201 [0.177, 0.229] | 0.228 [0.214, 0.241] |
| v2 hash (640 bits) | 0.116 [0.085, 0.149] | 0.122 [0.104, 0.142] | 0.094 [0.073, 0.118] | 0.113 [0.099, 0.126] |
| v2 head (640 bits) | 0.140 [0.106, 0.172] | 0.115 [0.097, 0.134] | 0.100 [0.078, 0.124] | 0.116 [0.102, 0.130] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.616 [0.565, 0.662] | 0.199 [0.178, 0.221] | 0.352 [0.312, 0.395] | 0.330 [0.309, 0.351] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.000 [0.000, 0.000] | 0.002 [0.000, 0.005] | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.002] |
| sharpness only (shortcut check) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| blockhash | 0.002 [0.000, 0.007] | 0.010 [0.005, 0.017] | 0.003 [0.000, 0.008] | 0.006 [0.003, 0.010] |
| dino_cls_sign | 0.038 [0.020, 0.056] | 0.026 [0.017, 0.035] | 0.026 [0.014, 0.040] | 0.028 [0.022, 0.035] |
| dino_patch_sign | 0.004 [0.000, 0.011] | 0.016 [0.008, 0.023] | 0.003 [0.000, 0.008] | 0.010 [0.006, 0.014] |
| iscc | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| pdq | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] |
| rhash | 0.002 [0.000, 0.007] | 0.015 [0.008, 0.023] | 0.003 [0.000, 0.008] | 0.009 [0.005, 0.013] |


### AUC, edits against benign changes

| method | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large head, 2048 bits (main score) | 0.979 [0.972, 0.984] | 0.991 [0.988, 0.994] | 0.975 [0.966, 0.982] | 0.983 [0.980, 0.986] |
| v3_large hash, 2048 bits | 0.884 [0.867, 0.900] | 0.839 [0.824, 0.856] | 0.874 [0.849, 0.894] | 0.869 [0.859, 0.879] |
| v3_small head, 640 bits (main score) | 0.922 [0.908, 0.935] | 0.926 [0.916, 0.937] | 0.905 [0.887, 0.923] | 0.922 [0.915, 0.930] |
| v3_small hash, 640 bits | 0.874 [0.856, 0.891] | 0.841 [0.827, 0.856] | 0.877 [0.855, 0.897] | 0.866 [0.856, 0.875] |
| v2 hash (640 bits) | 0.884 [0.867, 0.899] | 0.848 [0.833, 0.862] | 0.902 [0.882, 0.919] | 0.878 [0.869, 0.887] |
| v2 head (640 bits) | 0.880 [0.865, 0.895] | 0.868 [0.855, 0.881] | 0.900 [0.880, 0.916] | 0.885 [0.876, 0.893] |
| MADPHash-lite (our reduced version, 2,048 bits, not official) | 0.956 [0.946, 0.964] | 0.952 [0.944, 0.960] | 0.948 [0.932, 0.961] | 0.955 [0.949, 0.959] |
| PhotoDNA approximation (not the real PhotoDNA) | 0.921 [0.913, 0.929] | 0.917 [0.910, 0.923] | 0.923 [0.912, 0.933] | 0.922 [0.918, 0.927] |
| sharpness only (shortcut check) | 0.763 [0.750, 0.776] | 0.781 [0.768, 0.792] | 0.793 [0.776, 0.809] | 0.776 [0.767, 0.784] |
| blockhash | 0.826 [0.814, 0.840] | 0.761 [0.748, 0.775] | 0.824 [0.806, 0.841] | 0.805 [0.796, 0.813] |
| dino_cls_sign | 0.858 [0.840, 0.876] | 0.871 [0.858, 0.884] | 0.876 [0.854, 0.895] | 0.876 [0.866, 0.885] |
| dino_patch_sign | 0.802 [0.788, 0.817] | 0.763 [0.750, 0.776] | 0.805 [0.781, 0.827] | 0.796 [0.787, 0.805] |
| iscc | 0.882 [0.870, 0.895] | 0.874 [0.862, 0.884] | 0.894 [0.878, 0.908] | 0.885 [0.877, 0.892] |
| pdq | 0.852 [0.844, 0.861] | 0.869 [0.862, 0.876] | 0.875 [0.863, 0.885] | 0.868 [0.863, 0.873] |
| rhash | 0.821 [0.808, 0.833] | 0.764 [0.751, 0.776] | 0.831 [0.815, 0.846] | 0.805 [0.796, 0.812] |


### Paired differences (v3 minus the other method, 95% interval over photos)

'better' or 'worse' only when the interval leaves out 0. Not corrected for the number of comparisons.


| method | against | metric | fragfake | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | -0.072 [-0.085, -0.059] worse | -0.113 [-0.126, -0.099] worse | -0.074 [-0.091, -0.059] worse | -0.085 [-0.093, -0.078] worse |
| v3_large hash, 2048 bits | madphash_lite | fpr | -0.016 [-0.025, -0.008] better | +0.002 [-0.001, +0.005] unclear | -0.005 [-0.010, +0.000] unclear | -0.003 [-0.005, -0.000] better |
| v3_large hash, 2048 bits | madphash_lite | tpr | -0.185 [-0.217, -0.155] worse | -0.226 [-0.258, -0.198] worse | -0.130 [-0.159, -0.098] worse | -0.189 [-0.207, -0.173] worse |
| v3_large hash, 2048 bits | photodna_approx | auc | -0.037 [-0.052, -0.026] worse | -0.077 [-0.090, -0.065] worse | -0.049 [-0.068, -0.034] worse | -0.053 [-0.061, -0.046] worse |
| v3_large hash, 2048 bits | photodna_approx | fpr | +0.002 [-0.003, +0.009] unclear | +0.006 [+0.004, +0.009] worse | -0.002 [-0.007, +0.003] unclear | +0.003 [+0.001, +0.005] worse |
| v3_large hash, 2048 bits | photodna_approx | tpr | +0.152 [+0.117, +0.184] better | +0.045 [+0.016, +0.073] better | +0.104 [+0.070, +0.135] better | +0.102 [+0.082, +0.122] better |
| v3_large hash, 2048 bits | sharpness | auc | +0.121 [+0.101, +0.139] better | +0.059 [+0.041, +0.077] better | +0.080 [+0.060, +0.099] better | +0.093 [+0.082, +0.104] better |
| v3_large hash, 2048 bits | sharpness | fpr | -0.001 [-0.008, +0.005] unclear | +0.008 [+0.006, +0.010] worse | +0.003 [-0.001, +0.007] unclear | +0.005 [+0.003, +0.007] worse |
| v3_large hash, 2048 bits | sharpness | tpr | +0.606 [+0.569, +0.641] better | +0.374 [+0.345, +0.402] better | +0.580 [+0.534, +0.623] better | +0.514 [+0.493, +0.536] better |
| v3_large hash, 2048 bits | v2_hash | auc | +0.000 [-0.011, +0.011] unclear | -0.008 [-0.020, +0.003] unclear | -0.029 [-0.041, -0.016] worse | -0.008 [-0.015, -0.002] worse |
| v3_large hash, 2048 bits | v2_hash | fpr | -0.004 [-0.010, +0.002] unclear | +0.004 [+0.001, +0.006] worse | +0.006 [+0.003, +0.010] worse | +0.003 [+0.001, +0.005] worse |
| v3_large hash, 2048 bits | v2_hash | tpr | +0.096 [+0.067, +0.124] better | +0.141 [+0.116, +0.166] better | +0.040 [+0.012, +0.069] better | +0.101 [+0.083, +0.118] better |
| v3_large hash, 2048 bits | v2_head | auc | +0.004 [-0.007, +0.014] unclear | -0.029 [-0.040, -0.018] worse | -0.026 [-0.037, -0.014] worse | -0.016 [-0.022, -0.009] worse |
| v3_large hash, 2048 bits | v2_head | fpr | -0.009 [-0.017, -0.002] better | +0.003 [+0.000, +0.006] worse | +0.001 [-0.004, +0.005] unclear | +0.000 [-0.002, +0.003] unclear |
| v3_large hash, 2048 bits | v2_head | tpr | +0.087 [+0.060, +0.112] better | +0.117 [+0.092, +0.140] better | +0.032 [+0.008, +0.057] better | +0.086 [+0.071, +0.102] better |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | +0.023 [+0.015, +0.032] better | +0.039 [+0.031, +0.047] better | +0.027 [+0.012, +0.044] better | +0.028 [+0.023, +0.034] better |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | -0.018 [-0.027, -0.011] better | +0.003 [+0.000, +0.006] worse | -0.007 [-0.012, -0.003] better | -0.003 [-0.006, -0.001] better |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | +0.102 [+0.077, +0.129] better | +0.280 [+0.252, +0.311] better | +0.073 [+0.041, +0.108] better | +0.163 [+0.145, +0.181] better |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | +0.057 [+0.050, +0.064] better | +0.074 [+0.068, +0.080] better | +0.052 [+0.042, +0.062] better | +0.061 [+0.056, +0.065] better |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | -0.000 [-0.005, +0.005] unclear | +0.008 [+0.006, +0.010] worse | -0.004 [-0.008, -0.000] better | +0.003 [+0.001, +0.005] worse |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | +0.439 [+0.403, +0.473] better | +0.552 [+0.520, +0.583] better | +0.307 [+0.267, +0.349] better | +0.454 [+0.434, +0.475] better |
| v3_large head, 2048 bits (main score) | sharpness | auc | +0.216 [+0.202, +0.229] better | +0.210 [+0.198, +0.223] better | +0.182 [+0.164, +0.200] better | +0.207 [+0.199, +0.216] better |
| v3_large head, 2048 bits (main score) | sharpness | fpr | -0.004 [-0.010, +0.002] unclear | +0.009 [+0.007, +0.011] worse | +0.001 [-0.003, +0.004] unclear | +0.005 [+0.003, +0.006] worse |
| v3_large head, 2048 bits (main score) | sharpness | tpr | +0.893 [+0.872, +0.911] better | +0.880 [+0.861, +0.899] better | +0.783 [+0.748, +0.818] better | +0.865 [+0.852, +0.878] better |
| v3_large head, 2048 bits (main score) | v2_hash | auc | +0.095 [+0.081, +0.109] better | +0.143 [+0.129, +0.158] better | +0.073 [+0.056, +0.092] better | +0.105 [+0.097, +0.114] better |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | -0.006 [-0.013, -0.001] better | +0.005 [+0.002, +0.007] worse | +0.004 [+0.001, +0.007] worse | +0.003 [+0.001, +0.005] worse |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | +0.383 [+0.348, +0.418] better | +0.648 [+0.622, +0.678] better | +0.243 [+0.204, +0.286] better | +0.453 [+0.432, +0.475] better |
| v3_large head, 2048 bits (main score) | v2_head | auc | +0.098 [+0.085, +0.112] better | +0.123 [+0.110, +0.136] better | +0.075 [+0.059, +0.095] better | +0.098 [+0.090, +0.106] better |
| v3_large head, 2048 bits (main score) | v2_head | fpr | -0.012 [-0.020, -0.005] better | +0.004 [+0.002, +0.007] worse | -0.001 [-0.005, +0.002] unclear | +0.000 [-0.002, +0.002] unclear |
| v3_large head, 2048 bits (main score) | v2_head | tpr | +0.374 [+0.339, +0.409] better | +0.623 [+0.593, +0.652] better | +0.235 [+0.197, +0.275] better | +0.438 [+0.417, +0.461] better |
| v3_small hash, 640 bits | madphash_lite | auc | -0.082 [-0.096, -0.067] worse | -0.111 [-0.124, -0.098] worse | -0.071 [-0.087, -0.056] worse | -0.088 [-0.097, -0.080] worse |
| v3_small hash, 640 bits | madphash_lite | fpr | -0.016 [-0.025, -0.007] better | +0.000 [-0.002, +0.003] unclear | -0.003 [-0.008, +0.003] unclear | -0.003 [-0.005, -0.000] better |
| v3_small hash, 640 bits | madphash_lite | tpr | -0.211 [-0.245, -0.179] worse | -0.255 [-0.287, -0.225] worse | -0.141 [-0.168, -0.106] worse | -0.213 [-0.231, -0.195] worse |
| v3_small hash, 640 bits | photodna_approx | auc | -0.047 [-0.061, -0.034] worse | -0.075 [-0.087, -0.063] worse | -0.046 [-0.063, -0.031] worse | -0.056 [-0.064, -0.049] worse |
| v3_small hash, 640 bits | photodna_approx | fpr | +0.002 [-0.003, +0.008] unclear | +0.005 [+0.003, +0.007] worse | +0.001 [-0.004, +0.006] unclear | +0.003 [+0.002, +0.005] worse |
| v3_small hash, 640 bits | photodna_approx | tpr | +0.126 [+0.090, +0.162] better | +0.016 [-0.013, +0.047] unclear | +0.093 [+0.061, +0.123] better | +0.078 [+0.058, +0.098] better |
| v3_small hash, 640 bits | sharpness | auc | +0.111 [+0.091, +0.130] better | +0.060 [+0.043, +0.078] better | +0.084 [+0.064, +0.102] better | +0.090 [+0.079, +0.101] better |
| v3_small hash, 640 bits | sharpness | fpr | -0.001 [-0.007, +0.006] unclear | +0.006 [+0.005, +0.008] worse | +0.005 [+0.001, +0.010] worse | +0.005 [+0.003, +0.007] worse |
| v3_small hash, 640 bits | sharpness | tpr | +0.580 [+0.544, +0.617] better | +0.345 [+0.317, +0.372] better | +0.569 [+0.526, +0.612] better | +0.490 [+0.468, +0.513] better |
| v3_small hash, 640 bits | v2_hash | auc | -0.009 [-0.021, +0.001] unclear | -0.007 [-0.018, +0.004] unclear | -0.025 [-0.036, -0.013] worse | -0.012 [-0.018, -0.005] worse |
| v3_small hash, 640 bits | v2_hash | fpr | -0.004 [-0.010, +0.002] unclear | +0.002 [-0.000, +0.004] unclear | +0.009 [+0.005, +0.013] worse | +0.003 [+0.001, +0.005] worse |
| v3_small hash, 640 bits | v2_hash | tpr | +0.070 [+0.039, +0.100] better | +0.112 [+0.088, +0.136] better | +0.029 [-0.000, +0.059] unclear | +0.077 [+0.060, +0.094] better |
| v3_small hash, 640 bits | v2_head | auc | -0.006 [-0.017, +0.004] unclear | -0.027 [-0.037, -0.016] worse | -0.022 [-0.033, -0.011] worse | -0.019 [-0.025, -0.012] worse |
| v3_small hash, 640 bits | v2_head | fpr | -0.009 [-0.017, -0.002] better | +0.002 [-0.001, +0.004] unclear | +0.004 [-0.001, +0.008] unclear | +0.000 [-0.002, +0.003] unclear |
| v3_small hash, 640 bits | v2_head | tpr | +0.061 [+0.032, +0.090] better | +0.088 [+0.063, +0.112] better | +0.021 [-0.003, +0.047] unclear | +0.063 [+0.046, +0.079] better |
| v3_small head, 640 bits (main score) | madphash_lite | auc | -0.033 [-0.047, -0.021] worse | -0.026 [-0.037, -0.015] worse | -0.043 [-0.063, -0.020] worse | -0.032 [-0.040, -0.024] worse |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | -0.018 [-0.026, -0.010] better | +0.002 [-0.000, +0.005] unclear | -0.007 [-0.012, -0.003] better | -0.003 [-0.006, -0.001] better |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | -0.065 [-0.095, -0.035] worse | +0.093 [+0.063, +0.124] better | -0.031 [-0.064, +0.005] unclear | +0.001 [-0.016, +0.019] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | auc | +0.001 [-0.009, +0.011] unclear | +0.010 [+0.000, +0.019] better | -0.018 [-0.033, -0.003] worse | +0.000 [-0.007, +0.006] unclear |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | +0.000 [-0.005, +0.005] unclear | +0.007 [+0.005, +0.009] worse | -0.004 [-0.008, +0.000] unclear | +0.003 [+0.001, +0.004] worse |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | +0.272 [+0.237, +0.306] better | +0.365 [+0.333, +0.396] better | +0.203 [+0.166, +0.241] better | +0.292 [+0.274, +0.313] better |
| v3_small head, 640 bits (main score) | sharpness | auc | +0.160 [+0.142, +0.176] better | +0.145 [+0.131, +0.161] better | +0.112 [+0.089, +0.135] better | +0.146 [+0.137, +0.157] better |
| v3_small head, 640 bits (main score) | sharpness | fpr | -0.003 [-0.009, +0.002] unclear | +0.008 [+0.007, +0.010] worse | +0.001 [-0.003, +0.004] unclear | +0.004 [+0.003, +0.006] worse |
| v3_small head, 640 bits (main score) | sharpness | tpr | +0.726 [+0.695, +0.755] better | +0.693 [+0.667, +0.718] better | +0.679 [+0.641, +0.719] better | +0.704 [+0.687, +0.723] better |
| v3_small head, 640 bits (main score) | v2_hash | auc | +0.039 [+0.026, +0.053] better | +0.079 [+0.063, +0.093] better | +0.003 [-0.017, +0.025] unclear | +0.045 [+0.035, +0.054] better |
| v3_small head, 640 bits (main score) | v2_hash | fpr | -0.006 [-0.013, -0.000] better | +0.004 [+0.002, +0.006] worse | +0.004 [+0.001, +0.007] worse | +0.003 [+0.001, +0.004] worse |
| v3_small head, 640 bits (main score) | v2_hash | tpr | +0.216 [+0.185, +0.249] better | +0.461 [+0.431, +0.492] better | +0.139 [+0.103, +0.175] better | +0.291 [+0.271, +0.312] better |
| v3_small head, 640 bits (main score) | v2_head | auc | +0.042 [+0.029, +0.055] better | +0.058 [+0.044, +0.073] better | +0.005 [-0.014, +0.028] unclear | +0.037 [+0.028, +0.047] better |
| v3_small head, 640 bits (main score) | v2_head | fpr | -0.011 [-0.019, -0.005] better | +0.003 [+0.001, +0.006] worse | -0.001 [-0.005, +0.003] unclear | -0.000 [-0.002, +0.002] unclear |
| v3_small head, 640 bits (main score) | v2_head | tpr | +0.207 [+0.176, +0.238] better | +0.436 [+0.406, +0.466] better | +0.131 [+0.098, +0.167] better | +0.277 [+0.257, +0.297] better |


Number of data sets (all_sets left out) with each verdict:

| method | against | metric | better | unclear | worse |
|---|---|---|---|---|---|
| v3_large hash, 2048 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | madphash_lite | fpr | 1 | 2 | 0 |
| v3_large hash, 2048 bits | madphash_lite | tpr | 0 | 0 | 3 |
| v3_large hash, 2048 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_large hash, 2048 bits | photodna_approx | fpr | 0 | 2 | 1 |
| v3_large hash, 2048 bits | photodna_approx | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | sharpness | auc | 3 | 0 | 0 |
| v3_large hash, 2048 bits | sharpness | fpr | 0 | 2 | 1 |
| v3_large hash, 2048 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | v2_hash | auc | 0 | 2 | 1 |
| v3_large hash, 2048 bits | v2_hash | fpr | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_hash | tpr | 3 | 0 | 0 |
| v3_large hash, 2048 bits | v2_head | auc | 0 | 1 | 2 |
| v3_large hash, 2048 bits | v2_head | fpr | 1 | 1 | 1 |
| v3_large hash, 2048 bits | v2_head | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | madphash_lite | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | madphash_lite | fpr | 2 | 0 | 1 |
| v3_large head, 2048 bits (main score) | madphash_lite | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | photodna_approx | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | sharpness | fpr | 0 | 2 | 1 |
| v3_large head, 2048 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_hash | fpr | 1 | 0 | 2 |
| v3_large head, 2048 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | auc | 3 | 0 | 0 |
| v3_large head, 2048 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_large head, 2048 bits (main score) | v2_head | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | madphash_lite | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | madphash_lite | fpr | 1 | 2 | 0 |
| v3_small hash, 640 bits | madphash_lite | tpr | 0 | 0 | 3 |
| v3_small hash, 640 bits | photodna_approx | auc | 0 | 0 | 3 |
| v3_small hash, 640 bits | photodna_approx | fpr | 0 | 2 | 1 |
| v3_small hash, 640 bits | photodna_approx | tpr | 2 | 1 | 0 |
| v3_small hash, 640 bits | sharpness | auc | 3 | 0 | 0 |
| v3_small hash, 640 bits | sharpness | fpr | 0 | 1 | 2 |
| v3_small hash, 640 bits | sharpness | tpr | 3 | 0 | 0 |
| v3_small hash, 640 bits | v2_hash | auc | 0 | 2 | 1 |
| v3_small hash, 640 bits | v2_hash | fpr | 0 | 2 | 1 |
| v3_small hash, 640 bits | v2_hash | tpr | 2 | 1 | 0 |
| v3_small hash, 640 bits | v2_head | auc | 0 | 1 | 2 |
| v3_small hash, 640 bits | v2_head | fpr | 1 | 2 | 0 |
| v3_small hash, 640 bits | v2_head | tpr | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | madphash_lite | auc | 0 | 0 | 3 |
| v3_small head, 640 bits (main score) | madphash_lite | fpr | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | madphash_lite | tpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | auc | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | fpr | 0 | 2 | 1 |
| v3_small head, 640 bits (main score) | photodna_approx | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | auc | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | sharpness | fpr | 0 | 2 | 1 |
| v3_small head, 640 bits (main score) | sharpness | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | auc | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | v2_hash | fpr | 1 | 0 | 2 |
| v3_small head, 640 bits (main score) | v2_hash | tpr | 3 | 0 | 0 |
| v3_small head, 640 bits (main score) | v2_head | auc | 2 | 1 | 0 |
| v3_small head, 640 bits (main score) | v2_head | fpr | 1 | 1 | 1 |
| v3_small head, 640 bits (main score) | v2_head | tpr | 3 | 0 | 0 |


## TPR by edit size (all sets, labelled edits, all_benign thresholds)

| size | images | photos | v3_large head, 2048 bits (main score) | v3_large hash, 2048 bits | v3_small head, 640 bits (main score) | v3_small hash, 640 bits | v2 hash (640 bits) | v2 head (640 bits) | MADPHash-lite (our reduced version, 2,048 bits, not official) | PhotoDNA approximation (not the real PhotoDNA) | sharpness only (shortcut check) | blockhash | dino_cls_sign | dino_patch_sign | iscc | pdq | rhash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| large (over 15%) | 496 | 467 | 0.993 | 0.742 | 0.918 | 0.689 | 0.669 | 0.673 | 0.573 | 0.746 | 0.016 | 0.304 | 0.671 | 0.339 | 0.407 | 0.137 | 0.222 |
| medium (3-15%) | 670 | 655 | 0.928 | 0.211 | 0.718 | 0.237 | 0.231 | 0.225 | 0.142 | 0.164 | 0.003 | 0.006 | 0.257 | 0.010 | 0.055 | 0.010 | 0.003 |
| small (under 3%) | 229 | 229 | 0.608 | 0.054 | 0.314 | 0.048 | 0.057 | 0.048 | 0.035 | 0.009 | 0.000 | 0.004 | 0.083 | 0.000 | 0.000 | 0.000 | 0.004 |
| unknown | 1000 | 250 | 0.895 | 0.472 | 0.712 | 0.453 | 0.473 | 0.462 | 0.340 | 0.336 | 0.000 | 0.110 | 0.473 | 0.115 | 0.161 | 0.045 | 0.098 |


## TPR by edit tool (all sets, labelled edits, all_benign thresholds)

| generator | images | photos | v3_large head, 2048 bits (main score) | v3_large hash, 2048 bits | v3_small head, 640 bits (main score) | v3_small hash, 640 bits | v2 hash (640 bits) | v2 head (640 bits) | MADPHash-lite (our reduced version, 2,048 bits, not official) | PhotoDNA approximation (not the real PhotoDNA) | sharpness only (shortcut check) | blockhash | dino_cls_sign | dino_patch_sign | iscc | pdq | rhash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flux | 250 | 250 | 0.879 | 0.483 | 0.719 | 0.453 | 0.492 | 0.472 | 0.372 | 0.328 | 0.000 | 0.100 | 0.484 | 0.120 | 0.144 | 0.052 | 0.104 |
| Gemini-IG | 250 | 250 | 0.939 | 0.519 | 0.727 | 0.476 | 0.528 | 0.532 | 0.320 | 0.312 | 0.000 | 0.104 | 0.516 | 0.136 | 0.148 | 0.040 | 0.096 |
| GoT | 250 | 250 | 0.813 | 0.296 | 0.612 | 0.309 | 0.308 | 0.296 | 0.220 | 0.248 | 0.000 | 0.068 | 0.308 | 0.080 | 0.124 | 0.036 | 0.064 |
| brushnet, brushnet|juggernaut, juggernaut | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| brushnet, controlnet|juggernaut, sd1-5 | 1 | 1 | 1.000 | 0.000 | 0.667 | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, controlnet|sdxl, sd1-5 | 1 | 1 | 1.000 | 0.333 | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, inpaintanything|epicrealism, sd2 | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, inpaintanything|realisticvision, sd2 | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, powerpaint|dreamshaper, realisticvision | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, powerpaint|juggernaut, realisticvision | 1 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet, powerpaint|sdxl, realisticvision | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| brushnet|dreamshaper | 8 | 8 | 0.833 | 0.500 | 0.750 | 0.458 | 0.625 | 0.625 | 0.625 | 0.375 | 0.000 | 0.125 | 0.500 | 0.125 | 0.250 | 0.125 | 0.125 |
| brushnet|epicrealism | 11 | 11 | 1.000 | 0.848 | 0.909 | 0.879 | 0.727 | 0.818 | 0.727 | 0.636 | 0.000 | 0.182 | 0.909 | 0.273 | 0.455 | 0.273 | 0.273 |
| brushnet|juggernaut | 16 | 16 | 0.688 | 0.396 | 0.562 | 0.417 | 0.500 | 0.500 | 0.312 | 0.312 | 0.000 | 0.062 | 0.375 | 0.062 | 0.125 | 0.000 | 0.000 |
| brushnet|realisticvision | 17 | 17 | 0.843 | 0.549 | 0.706 | 0.529 | 0.529 | 0.588 | 0.529 | 0.412 | 0.000 | 0.176 | 0.647 | 0.235 | 0.235 | 0.118 | 0.118 |
| brushnet|sd1-5 | 7 | 7 | 1.000 | 0.810 | 0.905 | 0.857 | 0.857 | 0.857 | 0.714 | 0.429 | 0.000 | 0.429 | 0.857 | 0.429 | 0.286 | 0.286 | 0.286 |
| brushnet|sdxl | 14 | 14 | 0.905 | 0.571 | 0.786 | 0.595 | 0.571 | 0.643 | 0.643 | 0.429 | 0.000 | 0.214 | 0.500 | 0.143 | 0.286 | 0.143 | 0.143 |
| controlnet, brushnet|sd1-5, dreamshaper | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| controlnet, brushnet|sd1-5, epicrealism | 2 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.500 | 0.000 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 0.000 |
| controlnet, brushnet|sd1-5, juggernaut | 1 | 1 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| controlnet, brushnet|sd1-5, sd1-5 | 3 | 3 | 1.000 | 1.000 | 1.000 | 0.667 | 0.667 | 0.667 | 1.000 | 1.000 | 0.000 | 0.667 | 0.667 | 0.667 | 0.333 | 0.000 | 0.667 |
| controlnet, brushnet|sd1-5, sdxl | 1 | 1 | 1.000 | 0.000 | 0.667 | 0.667 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| controlnet, controlnet|sd1-5, sd1-5 | 5 | 5 | 1.000 | 1.000 | 1.000 | 0.933 | 1.000 | 1.000 | 0.600 | 1.000 | 0.000 | 0.200 | 0.800 | 0.400 | 0.600 | 0.200 | 0.200 |
| controlnet, hdpainter|sd1-5, sd1-5 | 1 | 1 | 1.000 | 0.667 | 0.333 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| controlnet, hdpainter|sd1-5, sd2 | 2 | 2 | 1.000 | 0.667 | 0.667 | 0.500 | 0.500 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 |
| controlnet, inpaintanything|sd1-5, sd2 | 4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.000 | 0.250 | 0.500 | 0.500 | 0.750 | 0.000 | 0.250 |
| controlnet, powerpaint|sd1-5, realisticvision | 3 | 3 | 1.000 | 0.556 | 0.778 | 0.778 | 0.667 | 0.667 | 0.667 | 0.333 | 0.000 | 0.333 | 0.667 | 0.333 | 0.333 | 0.333 | 0.333 |
| controlnet|sd1-5 | 60 | 60 | 0.806 | 0.561 | 0.678 | 0.494 | 0.500 | 0.517 | 0.450 | 0.467 | 0.017 | 0.217 | 0.483 | 0.300 | 0.300 | 0.133 | 0.100 |
| controlnet|sd1.5 | 10 | 10 | 0.867 | 0.600 | 0.733 | 0.600 | 0.900 | 0.800 | 0.200 | 0.500 | 0.000 | 0.300 | 0.200 | 0.200 | 0.200 | 0.000 | 0.300 |
| dalle2 | 895 | 895 | 0.918 | 0.270 | 0.706 | 0.260 | 0.227 | 0.225 | 0.158 | 0.273 | 0.006 | 0.060 | 0.288 | 0.053 | 0.118 | 0.025 | 0.042 |
| hdpainter, brushnet|sd1-5, juggernaut | 1 | 1 | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hdpainter, hdpainter|sd2, dreamshaper | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hdpainter, inpaintanything|dreamshaper, sd2 | 2 | 2 | 1.000 | 0.500 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.500 | 0.000 | 0.500 |
| hdpainter, inpaintanything|sd1-5, sd2 | 1 | 1 | 1.000 | 1.000 | 1.000 | 0.667 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hdpainter, inpaintanything|sd2, sd2 | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hdpainter, powerpaint|dreamshaper, realisticvision | 1 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hdpainter|dreamshaper | 25 | 25 | 0.813 | 0.680 | 0.747 | 0.640 | 0.720 | 0.720 | 0.520 | 0.440 | 0.000 | 0.120 | 0.640 | 0.280 | 0.240 | 0.120 | 0.120 |
| hdpainter|sd1-5 | 18 | 18 | 0.593 | 0.315 | 0.537 | 0.426 | 0.500 | 0.389 | 0.389 | 0.389 | 0.000 | 0.222 | 0.333 | 0.167 | 0.167 | 0.111 | 0.222 |
| hdpainter|sd2 | 26 | 26 | 0.821 | 0.654 | 0.769 | 0.667 | 0.615 | 0.615 | 0.500 | 0.538 | 0.000 | 0.231 | 0.577 | 0.192 | 0.269 | 0.154 | 0.077 |
| inpaintanything, brushnet|sd2, epicrealism | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| inpaintanything, controlnet|sd2, sd1-5 | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| inpaintanything, hdpainter|sd2, sd1-5 | 3 | 3 | 1.000 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 | 0.333 | 0.667 | 0.000 | 0.667 | 0.667 | 0.667 | 0.667 | 0.000 | 0.667 |
| inpaintanything, hdpainter|sd2, sd2 | 2 | 2 | 1.000 | 0.833 | 0.667 | 0.667 | 1.000 | 1.000 | 0.500 | 1.000 | 0.000 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.000 |
| inpaintanything, inpaintanything|sd2, sd2 | 2 | 2 | 0.833 | 0.000 | 0.667 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| inpaintanything, powerpaint|sd2, realisticvision | 3 | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 0.000 | 0.667 | 1.000 | 0.667 | 0.333 | 0.000 | 0.000 |
| inpaintanything|sd2 | 78 | 78 | 0.872 | 0.402 | 0.705 | 0.406 | 0.474 | 0.462 | 0.385 | 0.449 | 0.000 | 0.179 | 0.449 | 0.231 | 0.256 | 0.128 | 0.115 |
| powerpaint, brushnet|realisticvision, dreamshaper | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| powerpaint, brushnet|realisticvision, juggernaut | 1 | 1 | 1.000 | 0.000 | 1.000 | 0.333 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| powerpaint, controlnet|realisticvision, sd1-5 | 4 | 4 | 1.000 | 0.917 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.000 | 0.250 | 0.750 | 0.500 | 0.250 | 0.000 | 0.250 |
| powerpaint, hdpainter|realisticvision, sd1-5 | 1 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| powerpaint, hdpainter|realisticvision, sd2 | 1 | 1 | 0.667 | 0.667 | 1.000 | 0.667 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| powerpaint, inpaintanything|realisticvision, sd2 | 4 | 4 | 1.000 | 0.667 | 0.667 | 0.583 | 0.500 | 0.500 | 0.500 | 0.750 | 0.000 | 0.250 | 0.500 | 0.250 | 0.000 | 0.000 | 0.250 |
| powerpaint, powerpaint|realisticvision, realisticvision | 6 | 6 | 0.889 | 0.778 | 0.889 | 0.778 | 1.000 | 1.000 | 0.833 | 0.500 | 0.000 | 0.333 | 0.667 | 0.667 | 0.333 | 0.000 | 0.333 |
| powerpaint|realisticvision | 69 | 69 | 0.889 | 0.599 | 0.763 | 0.575 | 0.652 | 0.638 | 0.565 | 0.435 | 0.000 | 0.246 | 0.609 | 0.261 | 0.333 | 0.116 | 0.188 |
| removeanything|lama | 73 | 73 | 0.904 | 0.479 | 0.854 | 0.539 | 0.562 | 0.534 | 0.397 | 0.411 | 0.055 | 0.137 | 0.438 | 0.219 | 0.192 | 0.041 | 0.123 |
| step1xedit | 250 | 250 | 0.949 | 0.589 | 0.789 | 0.572 | 0.564 | 0.548 | 0.448 | 0.456 | 0.000 | 0.168 | 0.584 | 0.124 | 0.228 | 0.052 | 0.128 |


## FPR by benign change (all sets, labelled edits, all_benign thresholds)

| kind | images | photos | v3_large head, 2048 bits (main score) | v3_large hash, 2048 bits | v3_small head, 640 bits (main score) | v3_small hash, 640 bits | v2 hash (640 bits) | v2 head (640 bits) | MADPHash-lite (our reduced version, 2,048 bits, not official) | PhotoDNA approximation (not the real PhotoDNA) | sharpness only (shortcut check) | blockhash | dino_cls_sign | dino_patch_sign | iscc | pdq | rhash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hard:blur2 | 1592 | 1592 | 0.022 | 0.031 | 0.020 | 0.031 | 0.030 | 0.030 | 0.163 | 0.000 | 0.151 | 0.000 | 0.028 | 0.001 | 0.000 | 0.000 | 0.000 |
| hard:crop25 | 1592 | 1592 | 0.025 | 0.000 | 0.011 | 0.000 | 0.008 | 0.008 | 0.000 | 0.002 | 0.000 | 0.004 | 0.004 | 0.000 | 0.001 | 0.001 | 0.004 |
| hard:crop50 | 1592 | 1592 | 0.014 | 0.001 | 0.044 | 0.001 | 0.023 | 0.024 | 0.000 | 0.146 | 0.000 | 0.111 | 0.018 | 0.082 | 0.068 | 0.126 | 0.129 |
| hard:jpeg40 | 1592 | 1592 | 0.004 | 0.006 | 0.007 | 0.009 | 0.003 | 0.006 | 0.000 | 0.000 | 0.000 | 0.003 | 0.005 | 0.000 | 0.001 | 0.000 | 0.002 |
| hard:noise8 | 1592 | 1592 | 0.006 | 0.004 | 0.008 | 0.003 | 0.005 | 0.004 | 0.001 | 0.000 | 0.000 | 0.004 | 0.003 | 0.000 | 0.001 | 0.000 | 0.004 |
| hard:resize25 | 1592 | 1592 | 0.034 | 0.089 | 0.027 | 0.077 | 0.039 | 0.040 | 0.016 | 0.000 | 0.017 | 0.001 | 0.059 | 0.001 | 0.000 | 0.000 | 0.001 |
| v2:crop10 | 1592 | 1592 | 0.008 | 0.000 | 0.006 | 0.000 | 0.001 | 0.002 | 0.000 | 0.000 | 0.000 | 0.002 | 0.001 | 0.000 | 0.000 | 0.000 | 0.001 |
| v2:crop30 | 1592 | 1592 | 0.024 | 0.000 | 0.015 | 0.000 | 0.014 | 0.012 | 0.000 | 0.005 | 0.000 | 0.011 | 0.006 | 0.001 | 0.003 | 0.002 | 0.008 |
| v2:jpeg50 | 1592 | 1592 | 0.003 | 0.004 | 0.004 | 0.004 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.003 | 0.001 | 0.000 | 0.001 | 0.000 | 0.001 |
| v2:jpeg90 | 1592 | 1592 | 0.001 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| v2:resize_half | 1592 | 1592 | 0.002 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.001 |
| v2:size_match | 1592 | 1592 | 0.001 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| v2:webp75 | 1592 | 1592 | 0.007 | 0.002 | 0.006 | 0.004 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 | 0.000 | 0.000 | 0.001 |


## FPR by harmless AI copy (all sets, labelled edits, all_benign thresholds)

| kind | images | photos | v3_large head, 2048 bits (main score) | v3_large hash, 2048 bits | v3_small head, 640 bits (main score) | v3_small hash, 640 bits | v2 hash (640 bits) | v2 head (640 bits) | MADPHash-lite (our reduced version, 2,048 bits, not official) | PhotoDNA approximation (not the real PhotoDNA) | sharpness only (shortcut check) | blockhash | dino_cls_sign | dino_patch_sign | iscc | pdq | rhash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ai:sdxl:full | 401 | 401 | 0.014 | 0.001 | 0.006 | 0.002 | 0.015 | 0.010 | 0.000 | 0.000 | 0.000 | 0.002 | 0.005 | 0.000 | 0.000 | 0.000 | 0.002 |
| ai:sdxl:spliced | 199 | 199 | 0.023 | 0.000 | 0.015 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ai:taesd:full | 956 | 956 | 0.038 | 0.152 | 0.027 | 0.174 | 0.167 | 0.144 | 0.003 | 0.000 | 0.000 | 0.012 | 0.029 | 0.006 | 0.001 | 0.001 | 0.012 |
| ai:taesd:spliced | 636 | 636 | 0.135 | 0.011 | 0.117 | 0.025 | 0.019 | 0.009 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |


## Spread between seeds (all_benign thresholds)

| data | method | seeds | tpr_min | tpr_max | auc_min | auc_max |
|---|---|---|---|---|---|---|
| fragfake | v3_large hash, 2048 bits | 3 | 0.464 | 0.476 | 0.820 | 0.830 |
| fragfake | v3_large head, 2048 bits (main score) | 3 | 0.889 | 0.900 | 0.977 | 0.978 |
| fragfake | v3_small hash, 640 bits | 3 | 0.441 | 0.463 | 0.813 | 0.827 |
| fragfake | v3_small head, 640 bits (main score) | 3 | 0.703 | 0.722 | 0.908 | 0.922 |
| humanedit | v3_large hash, 2048 bits | 3 | 0.256 | 0.294 | 0.763 | 0.771 |
| humanedit | v3_large head, 2048 bits (main score) | 3 | 0.913 | 0.924 | 0.987 | 0.992 |
| humanedit | v3_small hash, 640 bits | 3 | 0.242 | 0.272 | 0.770 | 0.774 |
| humanedit | v3_small head, 640 bits (main score) | 3 | 0.696 | 0.716 | 0.915 | 0.928 |
| sagid_fresh | v3_large hash, 2048 bits | 3 | 0.546 | 0.572 | 0.825 | 0.834 |
| sagid_fresh | v3_large head, 2048 bits (main score) | 3 | 0.852 | 0.882 | 0.971 | 0.977 |
| sagid_fresh | v3_small hash, 640 bits | 3 | 0.536 | 0.570 | 0.832 | 0.842 |
| sagid_fresh | v3_small head, 640 bits (main score) | 3 | 0.742 | 0.764 | 0.889 | 0.911 |
| all_sets | v3_large hash, 2048 bits | 3 | 0.408 | 0.428 | 0.805 | 0.813 |
| all_sets | v3_large head, 2048 bits (main score) | 3 | 0.893 | 0.905 | 0.980 | 0.982 |
| all_sets | v3_small hash, 640 bits | 3 | 0.387 | 0.413 | 0.807 | 0.815 |
| all_sets | v3_small head, 640 bits (main score) | 3 | 0.716 | 0.721 | 0.911 | 0.919 |


## Localization: mean IoU of edited cells (map cut-offs from validation)

Target cells: at least half edited, or the most edited cell when none is. Every real edit with a known area counts, so this is not v2's published IoU rule.

| grid | size | method | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|---|
| 8 | all | v2 | 0.060 [0.049, 0.070] (n=895) | 0.253 [0.228, 0.278] (n=500) | 0.129 [0.116, 0.144] (n=1395) |
| 8 | all | v3_large | 0.576 [0.558, 0.594] (n=895) | 0.640 [0.616, 0.664] (n=500) | 0.599 [0.586, 0.613] (n=1395) |
| 8 | all | v3_small | 0.455 [0.440, 0.471] (n=895) | 0.533 [0.509, 0.558] (n=500) | 0.483 [0.470, 0.497] (n=1395) |
| 8 | large (over 15%) | v2 | 0.139 [0.115, 0.169] (n=254) | 0.445 [0.414, 0.475] (n=242) | 0.288 [0.261, 0.315] (n=496) |
| 8 | large (over 15%) | v3_large | 0.702 [0.684, 0.720] (n=254) | 0.787 [0.771, 0.803] (n=242) | 0.743 [0.731, 0.756] (n=496) |
| 8 | large (over 15%) | v3_small | 0.560 [0.537, 0.583] (n=254) | 0.689 [0.669, 0.711] (n=242) | 0.623 [0.605, 0.640] (n=496) |
| 8 | medium (3-15%) | v2 | 0.035 [0.024, 0.049] (n=512) | 0.118 [0.083, 0.160] (n=158) | 0.055 [0.043, 0.070] (n=670) |
| 8 | medium (3-15%) | v3_large | 0.574 [0.552, 0.596] (n=512) | 0.631 [0.598, 0.663] (n=158) | 0.588 [0.570, 0.605] (n=670) |
| 8 | medium (3-15%) | v3_small | 0.451 [0.433, 0.471] (n=512) | 0.482 [0.443, 0.525] (n=158) | 0.459 [0.441, 0.475] (n=670) |
| 8 | small (under 3%) | v2 | 0.000 [0.000, 0.000] (n=129) | 0.003 [0.000, 0.007] (n=100) | 0.001 [0.000, 0.003] (n=229) |
| 8 | small (under 3%) | v3_large | 0.337 [0.286, 0.393] (n=129) | 0.301 [0.244, 0.363] (n=100) | 0.321 [0.281, 0.364] (n=229) |
| 8 | small (under 3%) | v3_small | 0.261 [0.218, 0.312] (n=129) | 0.234 [0.185, 0.284] (n=100) | 0.249 [0.217, 0.284] (n=229) |
| 16 | all | v2 | 0.058 [0.049, 0.068] (n=895) | 0.250 [0.225, 0.275] (n=500) | 0.127 [0.114, 0.142] (n=1395) |
| 16 | all | v3_large | 0.572 [0.558, 0.585] (n=895) | 0.645 [0.624, 0.665] (n=500) | 0.598 [0.587, 0.611] (n=1395) |
| 16 | all | v3_small | 0.415 [0.401, 0.428] (n=895) | 0.482 [0.458, 0.503] (n=500) | 0.439 [0.427, 0.452] (n=1395) |
| 16 | large (over 15%) | v2 | 0.137 [0.113, 0.165] (n=254) | 0.439 [0.409, 0.468] (n=242) | 0.285 [0.258, 0.310] (n=496) |
| 16 | large (over 15%) | v3_large | 0.690 [0.674, 0.707] (n=254) | 0.789 [0.773, 0.805] (n=242) | 0.738 [0.726, 0.750] (n=496) |
| 16 | large (over 15%) | v3_small | 0.546 [0.526, 0.568] (n=254) | 0.660 [0.640, 0.681] (n=242) | 0.602 [0.587, 0.618] (n=496) |
| 16 | medium (3-15%) | v2 | 0.034 [0.024, 0.045] (n=512) | 0.116 [0.087, 0.150] (n=158) | 0.053 [0.042, 0.065] (n=670) |
| 16 | medium (3-15%) | v3_large | 0.549 [0.532, 0.565] (n=512) | 0.622 [0.596, 0.648] (n=158) | 0.566 [0.552, 0.580] (n=670) |
| 16 | medium (3-15%) | v3_small | 0.406 [0.390, 0.422] (n=512) | 0.429 [0.401, 0.458] (n=158) | 0.412 [0.397, 0.425] (n=670) |
| 16 | small (under 3%) | v2 | 0.002 [0.000, 0.007] (n=129) | 0.003 [0.000, 0.008] (n=100) | 0.003 [0.000, 0.006] (n=229) |
| 16 | small (under 3%) | v3_large | 0.432 [0.391, 0.475] (n=129) | 0.334 [0.286, 0.377] (n=100) | 0.389 [0.360, 0.417] (n=229) |
| 16 | small (under 3%) | v3_small | 0.188 [0.158, 0.224] (n=129) | 0.134 [0.110, 0.161] (n=100) | 0.164 [0.144, 0.186] (n=229) |


### IoU differences from v2

| method | grid | humanedit | sagid_fresh | all_sets |
|---|---|---|---|---|
| v3_large | 8 | +0.516 [+0.500, +0.535] better | +0.387 [+0.364, +0.411] better | +0.470 [+0.455, +0.485] better |
| v3_large | 16 | +0.514 [+0.500, +0.527] better | +0.395 [+0.375, +0.415] better | +0.471 [+0.459, +0.484] better |
| v3_small | 8 | +0.395 [+0.380, +0.413] better | +0.280 [+0.260, +0.300] better | +0.354 [+0.340, +0.367] better |
| v3_small | 16 | +0.356 [+0.343, +0.371] better | +0.232 [+0.215, +0.250] better | +0.312 [+0.300, +0.324] better |


## Three classes (benign, harmless AI copy, semantic edit), v2's kinds of benign image

| data | method | images | macro_f1 | correct_benign | correct_harmless_regen | correct_semantic_edit | benign_called_harmless | harmless_called_benign |
|---|---|---|---|---|---|---|---|---|
| fragfake | v3_large | 3200 | 0.922 [0.912, 0.931] | 0.971 | 0.898 | 0.894 | 0.023 | 0.079 |
| fragfake | v3_small | 3200 | 0.813 [0.799, 0.827] | 0.889 | 0.924 | 0.720 | 0.104 | 0.051 |
| fragfake | v2 | 3200 | 0.571 [0.554, 0.588] | 0.619 | 0.649 | 0.544 | 0.357 | 0.200 |
| humanedit | v3_large | 8255 | 0.883 [0.875, 0.891] | 0.961 | 0.799 | 0.914 | 0.032 | 0.127 |
| humanedit | v3_small | 8255 | 0.776 [0.767, 0.785] | 0.893 | 0.783 | 0.714 | 0.101 | 0.150 |
| humanedit | v2 | 8255 | 0.496 [0.482, 0.510] | 0.757 | 0.413 | 0.314 | 0.237 | 0.461 |
| sagid_fresh | v3_large | 4276 | 0.898 [0.887, 0.909] | 0.975 | 0.846 | 0.863 | 0.019 | 0.107 |
| sagid_fresh | v3_small | 4276 | 0.806 [0.793, 0.818] | 0.894 | 0.823 | 0.755 | 0.100 | 0.134 |
| sagid_fresh | v2 | 4276 | 0.567 [0.548, 0.584] | 0.638 | 0.467 | 0.640 | 0.351 | 0.430 |
| all_sets | v3_large | 15731 | 0.899 [0.894, 0.904] | 0.967 | 0.833 | 0.895 | 0.027 | 0.111 |
| all_sets | v3_small | 15731 | 0.795 [0.789, 0.801] | 0.892 | 0.824 | 0.725 | 0.101 | 0.125 |
| all_sets | v2 | 15731 | 0.548 [0.538, 0.557] | 0.702 | 0.477 | 0.478 | 0.288 | 0.398 |


## Notes

- Every number above was read from the CSV files named at the top.
- A v3 model with several seeds is scored as the mean over its seeds; the spread is in the seed table.
