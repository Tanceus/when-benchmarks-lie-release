# Results summary

Generated 2026-12-24 19:51 by make_all.py (last pass 36.0 min; finished steps are reused from checkpoints). config.yaml sha256[:12]=5ae977d60dce; seed=42.
Python 3.13.0, numpy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0, xgboost 3.2.0, torch 2.12.0+cpu.

## PRIMARY PROTOCOL: patient-grouped tuning (GroupKFold on subject# inside tuning), raw scores

### Main comparison: each adapted method vs the same learner unadapted (Holm over the first 6 rows)

Source: `results/robust_same_learner.csv`

| role | protocol | covariance | corpus | adapted | same_learner_unadapted | auc_adapted | auc_unadapted | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p | n_boot_valid | grid_settings | grid_settings_with_gain | median_paired_delta | q1_paired_delta | q3_paired_delta | holm_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main family (Holm) | patient-grouped tuning (primary) | centred | Sakar | coral | svm | 0.6845 | 0.6908 | -0.0063 | -0.0260 | 0.0129 | 0.5115 | 1000 | 16 | 4 | -0.0498 | -0.0847 | -0.0045 | 1.0000 |
| main family (Holm) | patient-grouped tuning (primary) | centred | Sakar | cc_coral | svm | 0.7166 | 0.6908 | 0.0258 | 0.0061 | 0.0475 | 0.0140 | 1000 | 16 | 10 | 0.0064 | -0.0117 | 0.0205 | 0.0839 |
| main family (Holm) | patient-grouped tuning (primary) |  | Sakar | dann | net | 0.6569 | 0.6393 | 0.0176 | -0.0292 | 0.0641 | 0.4695 | 1000 | 6 | 6 | 0.0263 | 0.0163 | 0.0510 | 1.0000 |
| main family (Holm) | patient-grouped tuning (primary) | centred | Oxford | coral | svm | 0.6484 | 0.7037 | -0.0553 | -0.1280 | 0.0115 | 0.1000 | 999 | 16 | 0 | -0.0379 | -0.0547 | -0.0285 | 0.5000 |
| main family (Holm) | patient-grouped tuning (primary) | centred | Oxford | cc_coral | svm | 0.6508 | 0.7037 | -0.0529 | -0.1305 | 0.0293 | 0.2140 | 999 | 16 | 0 | -0.0814 | -0.1003 | -0.0380 | 0.8560 |
| main family (Holm) | patient-grouped tuning (primary) |  | Oxford | dann | net | 0.6857 | 0.6773 | 0.0084 | -0.0300 | 0.0542 | 0.7680 | 999 | 6 | 5 | 0.0124 | 0.0024 | 0.0208 | 1.0000 |
| robustness | row-level tuning | centred | Sakar | coral | svm | 0.4320 | 0.5459 | -0.1139 | -0.1844 | -0.0447 | 0.0020 | 1000 | 16 | 4 | -0.0498 | -0.0847 | -0.0045 |  |
| robustness | row-level tuning | centred | Sakar | cc_coral | svm | 0.6216 | 0.5459 | 0.0758 | 0.0069 | 0.1327 | 0.0260 | 1000 | 16 | 10 | 0.0064 | -0.0117 | 0.0205 |  |
| robustness | row-level tuning |  | Sakar | dann | net | 0.6875 | 0.6175 | 0.0701 | 0.0278 | 0.1118 | 0.0020 | 1000 | 6 | 6 | 0.0263 | 0.0163 | 0.0510 |  |
| robustness | row-level tuning | centred | Oxford | coral | svm | 0.6379 | 0.7222 | -0.0843 | -0.2092 | 0.0407 | 0.1960 | 999 | 16 | 0 | -0.0379 | -0.0547 | -0.0285 |  |
| robustness | row-level tuning | centred | Oxford | cc_coral | svm | 0.6211 | 0.7222 | -0.1011 | -0.3273 | 0.1167 | 0.3660 | 999 | 16 | 0 | -0.0814 | -0.1003 | -0.0380 |  |
| robustness | row-level tuning |  | Oxford | dann | net | 0.6857 | 0.6773 | 0.0084 | -0.0300 | 0.0542 | 0.7680 | 999 | 6 | 5 | 0.0124 | 0.0024 | 0.0208 |  |
| robustness | library defaults | centred | Sakar | coral | svm | 0.5926 | 0.6506 | -0.0580 | -0.1179 | 0.0027 | 0.0659 | 1000 | 16 | 4 | -0.0498 | -0.0847 | -0.0045 |  |
| robustness | library defaults | centred | Sakar | cc_coral | svm | 0.6354 | 0.6506 | -0.0152 | -0.0880 | 0.0533 | 0.6793 | 1000 | 16 | 10 | 0.0064 | -0.0117 | 0.0205 |  |
| robustness | library defaults |  | Sakar | dann | net | 0.6552 | 0.6393 | 0.0159 | -0.0265 | 0.0546 | 0.4575 | 1000 | 6 | 6 | 0.0263 | 0.0163 | 0.0510 |  |
| robustness | library defaults | centred | Oxford | coral | svm | 0.6308 | 0.6606 | -0.0298 | -0.0896 | 0.0302 | 0.3840 | 999 | 16 | 0 | -0.0379 | -0.0547 | -0.0285 |  |
| robustness | library defaults | centred | Oxford | cc_coral | svm | 0.6434 | 0.6606 | -0.0172 | -0.2216 | 0.1895 | 0.8340 | 999 | 16 | 0 | -0.0814 | -0.1003 | -0.0380 |  |
| robustness | library defaults |  | Oxford | dann | net | 0.6618 | 0.6305 | 0.0312 | -0.0157 | 0.0848 | 0.2040 | 999 | 6 | 5 | 0.0124 | 0.0024 | 0.0208 |  |
| robustness | grid median | centred | Sakar | coral | svm | 0.6277 | 0.6775 | -0.0498 | -0.0803 | -0.0089 | 0.0120 | 1000 | 16 | 4 | -0.0498 | -0.0847 | -0.0045 |  |
| robustness | grid median | centred | Sakar | cc_coral | svm | 0.6683 | 0.6775 | -0.0092 | -0.0474 | 0.0392 | 0.8631 | 1000 | 16 | 10 | 0.0064 | -0.0117 | 0.0205 |  |
| robustness | grid median |  | Sakar | dann | net | 0.6561 | 0.6284 | 0.0277 | -0.0093 | 0.0686 | 0.1399 | 1000 | 6 | 6 | 0.0263 | 0.0163 | 0.0510 |  |
| robustness | grid median | centred | Oxford | coral | svm | 0.6579 | 0.7202 | -0.0623 | -0.1145 | 0.0267 | 0.2760 | 999 | 16 | 0 | -0.0379 | -0.0547 | -0.0285 |  |
| robustness | grid median | centred | Oxford | cc_coral | svm | 0.6368 | 0.7202 | -0.0833 | -0.2453 | 0.1067 | 0.3700 | 999 | 16 | 0 | -0.0814 | -0.1003 | -0.0380 |  |
| robustness | grid median |  | Oxford | dann | net | 0.6667 | 0.6539 | 0.0128 | -0.0250 | 0.0500 | 0.4260 | 999 | 6 | 5 | 0.0124 | 0.0024 | 0.0208 |  |
| robustness | row-level tuning | uncentred | Sakar | coral | svm | 0.4813 | 0.5459 | -0.0646 | -0.1502 | 0.0199 | 0.1339 | 1000 | 16 | 11 | 0.0041 | -0.0215 | 0.0336 |  |
| robustness | row-level tuning | uncentred | Sakar | cc_coral | svm | 0.6769 | 0.5459 | 0.1311 | 0.0736 | 0.1856 | 0.0020 | 1000 | 16 | 10 | 0.0142 | -0.0091 | 0.0444 |  |
| robustness | row-level tuning | uncentred | Oxford | coral | svm | 0.6494 | 0.7222 | -0.0728 | -0.1974 | 0.0550 | 0.2840 | 999 | 16 | 1 | -0.0344 | -0.0438 | -0.0215 |  |
| robustness | row-level tuning | uncentred | Oxford | cc_coral | svm | 0.5755 | 0.7222 | -0.1468 | -0.3907 | 0.1022 | 0.2340 | 999 | 16 | 0 | -0.0819 | -0.1177 | -0.0227 |  |
| robustness | patient-grouped tuning (primary) | uncentred | Sakar | coral | svm | 0.6951 | 0.6908 | 0.0044 | -7.518e-04 | 0.0100 | 0.1019 | 1000 | 16 | 11 | 0.0041 | -0.0215 | 0.0336 |  |
| robustness | patient-grouped tuning (primary) | uncentred | Sakar | cc_coral | svm | 0.7070 | 0.6908 | 0.0162 | -5.004e-04 | 0.0351 | 0.0639 | 1000 | 16 | 10 | 0.0142 | -0.0091 | 0.0444 |  |
| robustness | patient-grouped tuning (primary) | uncentred | Oxford | coral | svm | 0.6515 | 0.7037 | -0.0522 | -0.1138 | 0.0045 | 0.0660 | 999 | 16 | 1 | -0.0344 | -0.0438 | -0.0215 |  |
| robustness | patient-grouped tuning (primary) | uncentred | Oxford | cc_coral | svm | 0.6716 | 0.7037 | -0.0320 | -0.0950 | 0.0393 | 0.3480 | 999 | 16 | 0 | -0.0819 | -0.1177 | -0.0227 |  |
| robustness | library defaults | uncentred | Sakar | coral | svm | 0.6928 | 0.6506 | 0.0422 | -0.0030 | 0.0830 | 0.0659 | 1000 | 16 | 11 | 0.0041 | -0.0215 | 0.0336 |  |
| robustness | library defaults | uncentred | Sakar | cc_coral | svm | 0.6661 | 0.6506 | 0.0155 | -0.0407 | 0.0661 | 0.5734 | 1000 | 16 | 10 | 0.0142 | -0.0091 | 0.0444 |  |
| robustness | library defaults | uncentred | Oxford | coral | svm | 0.6380 | 0.6606 | -0.0227 | -0.0790 | 0.0327 | 0.5000 | 999 | 16 | 1 | -0.0344 | -0.0438 | -0.0215 |  |
| robustness | library defaults | uncentred | Oxford | cc_coral | svm | 0.6426 | 0.6606 | -0.0181 | -0.2206 | 0.2054 | 0.8340 | 999 | 16 | 0 | -0.0819 | -0.1177 | -0.0227 |  |
| robustness | grid median | uncentred | Sakar | coral | svm | 0.6936 | 0.6775 | 0.0161 | -0.0073 | 0.0436 | 0.1558 | 1000 | 16 | 11 | 0.0041 | -0.0215 | 0.0336 |  |
| robustness | grid median | uncentred | Sakar | cc_coral | svm | 0.6836 | 0.6775 | 0.0061 | -0.0241 | 0.0422 | 0.5894 | 1000 | 16 | 10 | 0.0142 | -0.0091 | 0.0444 |  |
| robustness | grid median | uncentred | Oxford | coral | svm | 0.6654 | 0.7202 | -0.0547 | -0.0945 | 0.0319 | 0.3140 | 999 | 16 | 1 | -0.0344 | -0.0438 | -0.0215 |  |
| robustness | grid median | uncentred | Oxford | cc_coral | svm | 0.6426 | 0.7202 | -0.0776 | -0.2456 | 0.1184 | 0.3560 | 999 | 16 | 0 | -0.0819 | -0.1177 | -0.0227 |  |


### Transfer between the external corpora, next to transfer from UCI (library defaults)

Source: `results/external_transfer.csv`

| target | learner | source | source_rows | source_subjects | source_positive_rate | auc | cboot_ci_lo | cboot_ci_hi | n_boot_valid | delta_vs_uci | delta_ci_lo | delta_ci_hi | delta_p | delta_holm_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sakar | logreg | UCI | 4700 | 42 | 0.4313 | 0.7242 | 0.6544 | 0.7907 | 1000 |  |  |  |  |  |
| Sakar | logreg | Oxford | 195 | 32 | 0.7538 | 0.7055 | 0.6409 | 0.7699 | 1000 | -0.0186 | -0.0681 | 0.0313 | 0.4416 | 0.8831 |
| Sakar | svm | UCI | 4700 | 42 | 0.4313 | 0.6506 | 0.5854 | 0.7116 | 1000 |  |  |  |  |  |
| Sakar | svm | Oxford | 195 | 32 | 0.7538 | 0.6427 | 0.5733 | 0.7089 | 1000 | -0.0079 | -0.0686 | 0.0527 | 0.8252 | 0.8831 |
| Oxford | logreg | UCI | 4700 | 42 | 0.4313 | 0.6735 | 0.4743 | 0.8478 | 999 |  |  |  |  |  |
| Oxford | logreg | Sakar | 756 | 252 | 0.7460 | 0.7799 | 0.6128 | 0.9306 | 999 | 0.1064 | -0.0087 | 0.2498 | 0.0720 | 0.2880 |
| Oxford | svm | UCI | 4700 | 42 | 0.4313 | 0.6606 | 0.4592 | 0.8534 | 999 |  |  |  |  |  |
| Oxford | svm | Sakar | 756 | 252 | 0.7460 | 0.4949 | 0.3367 | 0.6491 | 999 | -0.1657 | -0.3993 | 0.0937 | 0.2040 | 0.6120 |


### Logistic regression at library defaults vs the adapted methods (uncorrected)

Source: `results/robust_logreg_default.csv`

| corpus | model_a | model_b | settings_b | auc_a | auc_b | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p_uncorrected |
|---|---|---|---|---|---|---|---|---|---|
| Sakar | logreg at library defaults | coral | patient-grouped tuning (primary) | 0.7242 | 0.6845 | 0.0397 | 0.0055 | 0.0771 | 0.0320 |
| Sakar | logreg at library defaults | cc_coral | patient-grouped tuning (primary) | 0.7242 | 0.7166 | 0.0076 | -0.0172 | 0.0307 | 0.5894 |
| Sakar | logreg at library defaults | dann | patient-grouped tuning (primary) | 0.7242 | 0.6569 | 0.0672 | 0.0092 | 0.1206 | 0.0240 |
| Sakar | logreg at library defaults | coral | library defaults | 0.7242 | 0.5926 | 0.1315 | 0.0626 | 0.2062 | 0.0040 |
| Sakar | logreg at library defaults | cc_coral | library defaults | 0.7242 | 0.6354 | 0.0888 | 0.0311 | 0.1502 | 0.0020 |
| Sakar | logreg at library defaults | dann | library defaults | 0.7242 | 0.6552 | 0.0690 | 0.0171 | 0.1250 | 0.0140 |
| Sakar | logreg at library defaults | coral | grid median | 0.7242 | 0.6277 | 0.0965 | 0.0323 | 0.1605 | 0.0060 |
| Sakar | logreg at library defaults | cc_coral | grid median | 0.7242 | 0.6683 | 0.0559 | 0.0040 | 0.1091 | 0.0380 |
| Sakar | logreg at library defaults | dann | grid median | 0.7242 | 0.6561 | 0.0681 | 0.0135 | 0.1201 | 0.0220 |
| Sakar | logreg at library defaults | coral | row-level tuning | 0.7242 | 0.4320 | 0.2922 | 0.1823 | 0.4045 | 0.0020 |
| Sakar | logreg at library defaults | cc_coral | row-level tuning | 0.7242 | 0.6216 | 0.1025 | 0.0422 | 0.1690 | 0.0060 |
| Sakar | logreg at library defaults | dann | row-level tuning | 0.7242 | 0.6875 | 0.0366 | -0.0146 | 0.0901 | 0.1998 |
| Oxford | logreg at library defaults | coral | patient-grouped tuning (primary) | 0.6735 | 0.6484 | 0.0251 | -0.1663 | 0.2145 | 0.7540 |
| Oxford | logreg at library defaults | cc_coral | patient-grouped tuning (primary) | 0.6735 | 0.6508 | 0.0227 | -0.1406 | 0.1858 | 0.7180 |
| Oxford | logreg at library defaults | dann | patient-grouped tuning (primary) | 0.6735 | 0.6857 | -0.0122 | -0.1832 | 0.1518 | 0.9000 |
| Oxford | logreg at library defaults | coral | library defaults | 0.6735 | 0.6308 | 0.0427 | -0.1154 | 0.2183 | 0.6840 |
| Oxford | logreg at library defaults | cc_coral | library defaults | 0.6735 | 0.6434 | 0.0300 | -0.2043 | 0.2549 | 0.7740 |
| Oxford | logreg at library defaults | dann | library defaults | 0.6735 | 0.6618 | 0.0117 | -0.1598 | 0.1830 | 0.8620 |
| Oxford | logreg at library defaults | coral | grid median | 0.6735 | 0.6579 | 0.0156 | -0.1425 | 0.1633 | 0.9180 |
| Oxford | logreg at library defaults | cc_coral | grid median | 0.6735 | 0.6368 | 0.0366 | -0.1835 | 0.2452 | 0.6640 |
| Oxford | logreg at library defaults | dann | grid median | 0.6735 | 0.6667 | 0.0067 | -0.1678 | 0.1729 | 0.8980 |
| Oxford | logreg at library defaults | coral | row-level tuning | 0.6735 | 0.6379 | 0.0356 | -0.1992 | 0.2682 | 0.8220 |
| Oxford | logreg at library defaults | cc_coral | row-level tuning | 0.6735 | 0.6211 | 0.0524 | -0.1873 | 0.2821 | 0.6040 |
| Oxford | logreg at library defaults | dann | row-level tuning | 0.6735 | 0.6857 | -0.0122 | -0.1832 | 0.1518 | 0.9000 |


### Single DANN settings vs the source-only network (uncorrected)

Source: `results/robust_dann_settings.csv`

| corpus | grl_final | lr | auc_dann | auc_source_only | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p_uncorrected | seeds_averaged |
|---|---|---|---|---|---|---|---|---|---|
| Sakar | 0.5000 | 5.000e-04 | 0.6525 | 0.6175 | 0.0351 | -0.0081 | 0.0758 | 0.1279 | 3 |
| Sakar | 0.5000 | 0.0010 | 0.6394 | 0.6393 | 5.233e-05 | -0.0575 | 0.0519 | 0.9810 | 3 |
| Sakar | 1.0000 | 5.000e-04 | 0.6875 | 0.6175 | 0.0701 | 0.0278 | 0.1118 | 0.0020 | 3 |
| Sakar | 1.0000 | 0.0010 | 0.6552 | 0.6393 | 0.0159 | -0.0265 | 0.0546 | 0.4575 | 3 |
| Sakar | 2.0000 | 5.000e-04 | 0.6738 | 0.6175 | 0.0563 | 0.0191 | 0.0912 | 0.0040 | 3 |
| Sakar | 2.0000 | 0.0010 | 0.6569 | 0.6393 | 0.0176 | -0.0292 | 0.0641 | 0.4695 | 3 |
| Oxford | 0.5000 | 5.000e-04 | 0.6776 | 0.6773 | 3.307e-04 | -0.0352 | 0.0372 | 0.9780 | 3 |
| Oxford | 0.5000 | 0.0010 | 0.6528 | 0.6305 | 0.0223 | -0.0185 | 0.0606 | 0.2320 | 3 |
| Oxford | 1.0000 | 5.000e-04 | 0.6857 | 0.6773 | 0.0084 | -0.0300 | 0.0542 | 0.7680 | 3 |
| Oxford | 1.0000 | 0.0010 | 0.6618 | 0.6305 | 0.0312 | -0.0157 | 0.0848 | 0.2040 | 3 |
| Oxford | 2.0000 | 5.000e-04 | 0.6717 | 0.6773 | -0.0056 | -0.0676 | 0.0477 | 0.9060 | 3 |
| Oxford | 2.0000 | 0.0010 | 0.6469 | 0.6305 | 0.0163 | -0.0499 | 0.0801 | 0.5520 | 3 |


### Source-only network (the unadapted base of DANN)

Source: `results/robust_source_only_metrics.csv`

| corpus | lr | seeds_averaged | acc | f1 | auc | sens | spec | bal |
|---|---|---|---|---|---|---|---|---|
| Sakar | 0.0010 | 3 | 0.5564 | 0.6115 | 0.6393 | 0.5030 | 0.7135 | 0.6082 |
| Oxford | 5.000e-04 | 3 | 0.4547 | 0.4429 | 0.6773 | 0.2880 | 0.9653 | 0.6266 |


### Fragility of the main claims

Source: `results/tables/robust_fragility.csv`

| claim | corpus | row-level tuning | grouped tuning, centred (primary) | library defaults | grid median | grouped tuning, uncentred |
|---|---|---|---|---|---|---|
| CC-CORAL gain over the same SVM | Sakar | +0.076 (p=0.026) | +0.026 (p=0.014) | -0.015 (p=0.679) | -0.009 (p=0.863) | +0.016 (p=0.064) |
| CC-CORAL gain over the same SVM | Oxford | -0.101 (p=0.366) | -0.053 (p=0.214) | -0.017 (p=0.834) | -0.083 (p=0.370) | -0.032 (p=0.348) |
| CORAL AUC | Sakar | 0.432 | 0.684 | 0.593 | 0.628 | 0.695 |
| CORAL AUC | Oxford | 0.638 | 0.648 | 0.631 | 0.658 | 0.652 |
| LogReg AUC | Sakar | 0.724 | 0.679 | 0.724 | 0.723 |  |
| LogReg AUC | Oxford | 0.673 | 0.765 | 0.673 | 0.677 |  |


### Fragility, with intervals

Source: `results/robust_fragility.csv`

| claim | corpus | condition | value | cboot_ci_lo | cboot_ci_hi | cboot_p |
|---|---|---|---|---|---|---|
| CC-CORAL gain over the same SVM | Sakar | row-level tuning | 0.0758 | 0.0069 | 0.1327 | 0.0260 |
| CC-CORAL gain over the same SVM | Sakar | grouped tuning, centred (primary) | 0.0258 | 0.0061 | 0.0475 | 0.0140 |
| CC-CORAL gain over the same SVM | Sakar | library defaults | -0.0152 | -0.0880 | 0.0533 | 0.6793 |
| CC-CORAL gain over the same SVM | Sakar | grid median | -0.0092 | -0.0474 | 0.0392 | 0.8631 |
| CC-CORAL gain over the same SVM | Sakar | grouped tuning, uncentred | 0.0162 | -5.004e-04 | 0.0351 | 0.0639 |
| CORAL AUC | Sakar | row-level tuning | 0.4320 | 0.3679 | 0.4962 |  |
| CORAL AUC | Sakar | grouped tuning, centred (primary) | 0.6845 | 0.6161 | 0.7504 |  |
| CORAL AUC | Sakar | library defaults | 0.5926 | 0.5394 | 0.6461 |  |
| CORAL AUC | Sakar | grid median | 0.6277 | 0.5758 | 0.6856 |  |
| CORAL AUC | Sakar | grouped tuning, uncentred | 0.6951 | 0.6198 | 0.7645 |  |
| LogReg AUC | Sakar | row-level tuning | 0.7242 | 0.6544 | 0.7907 |  |
| LogReg AUC | Sakar | grouped tuning, centred (primary) | 0.6789 | 0.6055 | 0.7484 |  |
| LogReg AUC | Sakar | library defaults | 0.7242 | 0.6544 | 0.7907 |  |
| LogReg AUC | Sakar | grid median | 0.7226 | 0.6515 | 0.7893 |  |
| CC-CORAL gain over the same SVM | Oxford | row-level tuning | -0.1011 | -0.3273 | 0.1167 | 0.3660 |
| CC-CORAL gain over the same SVM | Oxford | grouped tuning, centred (primary) | -0.0529 | -0.1305 | 0.0293 | 0.2140 |
| CC-CORAL gain over the same SVM | Oxford | library defaults | -0.0172 | -0.2216 | 0.1895 | 0.8340 |
| CC-CORAL gain over the same SVM | Oxford | grid median | -0.0833 | -0.2453 | 0.1067 | 0.3700 |
| CC-CORAL gain over the same SVM | Oxford | grouped tuning, uncentred | -0.0320 | -0.0950 | 0.0393 | 0.3480 |
| CORAL AUC | Oxford | row-level tuning | 0.6379 | 0.4214 | 0.8694 |  |
| CORAL AUC | Oxford | grouped tuning, centred (primary) | 0.6484 | 0.4663 | 0.8063 |  |
| CORAL AUC | Oxford | library defaults | 0.6308 | 0.4215 | 0.8390 |  |
| CORAL AUC | Oxford | grid median | 0.6579 | 0.4772 | 0.8413 |  |
| CORAL AUC | Oxford | grouped tuning, uncentred | 0.6515 | 0.4626 | 0.8088 |  |
| LogReg AUC | Oxford | row-level tuning | 0.6735 | 0.4743 | 0.8478 |  |
| LogReg AUC | Oxford | grouped tuning, centred (primary) | 0.7653 | 0.5883 | 0.9066 |  |
| LogReg AUC | Oxford | library defaults | 0.6735 | 0.4743 | 0.8478 |  |
| LogReg AUC | Oxford | grid median | 0.6770 | 0.4833 | 0.8491 |  |


### Grid robustness: AUC over the full hyper-parameter grid and at library defaults

Source: `results/robust_grid_summary.csv`

| method | corpus | covariance | n_settings | median | q1 | q3 | min | max | at_defaults | at_grouped_tuning | share_settings_above_0.5 | seeds_averaged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | UCI random split |  | 6 | 0.6356 | 0.6241 | 0.6395 | 0.6087 | 0.6399 | 0.6385 | 0.6087 | 1.0000 | 1 |
| svm | UCI random split |  | 16 | 0.7509 | 0.6788 | 0.8535 | 0.6160 | 0.8958 | 0.8284 | 0.6160 | 1.0000 | 1 |
| rf | UCI random split |  | 36 | 0.9470 | 0.9434 | 0.9479 | 0.9306 | 0.9493 | 0.9459 | 0.9464 | 1.0000 | 1 |
| xgb | UCI random split |  | 27 | 0.9656 | 0.9498 | 0.9691 | 0.8359 | 0.9719 | 0.9705 | 0.9667 | 1.0000 | 1 |
| stack | UCI random split |  | 15552 | 0.0503 | 0.0417 | 0.0647 | 0.0316 | 0.3840 | 0.0410 | 0.0445 | 0.0000 | 1 |
| logreg | UCI held-out patients |  | 6 | 0.3816 | 0.3771 | 0.4034 | 0.3768 | 0.4379 | 0.3777 | 0.4250 | 0.0000 | 1 |
| svm | UCI held-out patients |  | 16 | 0.3961 | 0.3732 | 0.4118 | 0.3219 | 0.4259 | 0.4118 | 0.3746 | 0.0000 | 1 |
| rf | UCI held-out patients |  | 36 | 0.4221 | 0.4148 | 0.4273 | 0.4072 | 0.4334 | 0.4295 | 0.4096 | 0.0000 | 1 |
| xgb | UCI held-out patients |  | 27 | 0.4595 | 0.4453 | 0.4712 | 0.4181 | 0.4810 | 0.4738 | 0.4138 | 0.0000 | 1 |
| logreg | Sakar |  | 6 | 0.7226 | 0.7143 | 0.7238 | 0.6789 | 0.7242 | 0.7242 | 0.6789 | 1.0000 | 1 |
| svm | Sakar |  | 16 | 0.6775 | 0.6411 | 0.6969 | 0.5459 | 0.7416 | 0.6506 | 0.6908 | 1.0000 | 1 |
| rf | Sakar |  | 36 | 0.5912 | 0.5819 | 0.6009 | 0.5659 | 0.6169 | 0.6144 | 0.5968 | 1.0000 | 1 |
| xgb | Sakar |  | 27 | 0.5905 | 0.5722 | 0.6560 | 0.5328 | 0.6762 | 0.5306 | 0.5568 | 1.0000 | 1 |
| stack | Sakar |  | 15552 | 0.3220 | 0.2980 | 0.3494 | 0.2368 | 0.4813 | 0.3533 | 0.3329 | 0.0000 | 1 |
| net | Sakar |  | 2 | 0.6284 | 0.6229 | 0.6338 | 0.6175 | 0.6393 | 0.6393 | 0.6393 | 1.0000 | 3 |
| coral | Sakar | centred | 16 | 0.6277 | 0.5569 | 0.6961 | 0.4320 | 0.7474 | 0.5926 | 0.6845 | 0.7500 | 1 |
| coral | Sakar | uncentred | 16 | 0.6936 | 0.6471 | 0.7193 | 0.4813 | 0.7395 | 0.6928 | 0.6951 | 0.8750 | 1 |
| cc_coral | Sakar | centred | 16 | 0.6683 | 0.6327 | 0.7172 | 0.6216 | 0.7341 | 0.6354 | 0.7166 | 1.0000 | 1 |
| cc_coral | Sakar | uncentred | 16 | 0.6836 | 0.6742 | 0.7071 | 0.6618 | 0.7243 | 0.6661 | 0.7070 | 1.0000 | 1 |
| dann | Sakar |  | 6 | 0.6561 | 0.6532 | 0.6696 | 0.6394 | 0.6875 | 0.6552 | 0.6569 | 1.0000 | 3 |
| logreg | Oxford |  | 6 | 0.6770 | 0.6734 | 0.7022 | 0.6716 | 0.7653 | 0.6735 | 0.7653 | 1.0000 | 1 |
| svm | Oxford |  | 16 | 0.7202 | 0.6823 | 0.7232 | 0.6606 | 0.7513 | 0.6606 | 0.7037 | 1.0000 | 1 |
| rf | Oxford |  | 36 | 0.6487 | 0.6388 | 0.6717 | 0.6283 | 0.7229 | 0.6351 | 0.6382 | 1.0000 | 1 |
| xgb | Oxford |  | 27 | 0.6624 | 0.6315 | 0.6986 | 0.5988 | 0.7579 | 0.6494 | 0.6147 | 1.0000 | 1 |
| stack | Oxford |  | 15552 | 0.2874 | 0.2684 | 0.3121 | 0.2052 | 0.3627 | 0.3411 | 0.3459 | 0.0000 | 1 |
| net | Oxford |  | 2 | 0.6539 | 0.6422 | 0.6656 | 0.6305 | 0.6773 | 0.6305 | 0.6773 | 1.0000 | 3 |
| coral | Oxford | centred | 16 | 0.6579 | 0.6458 | 0.6848 | 0.6308 | 0.7056 | 0.6308 | 0.6484 | 1.0000 | 1 |
| coral | Oxford | uncentred | 16 | 0.6654 | 0.6510 | 0.6888 | 0.6380 | 0.7219 | 0.6380 | 0.6515 | 1.0000 | 1 |
| cc_coral | Oxford | centred | 16 | 0.6368 | 0.6095 | 0.6491 | 0.5855 | 0.6925 | 0.6434 | 0.6508 | 1.0000 | 1 |
| cc_coral | Oxford | uncentred | 16 | 0.6426 | 0.5755 | 0.6700 | 0.5574 | 0.7065 | 0.6426 | 0.6716 | 1.0000 | 1 |
| dann | Oxford |  | 6 | 0.6667 | 0.6551 | 0.6762 | 0.6469 | 0.6857 | 0.6618 | 0.6857 | 1.0000 | 3 |


### Stacking audit: checks

Source: `results/stacking_audit_checks.csv`

| features | check | passed | detail |
|---|---|---|---|
| f18 | classes are [0, 1] in the stack, the meta-learner and every base learner | yes |  |
| f18 | meta-features are the base learners' P(class 1), in the order rf, xgb, svm | yes |  |
| f18 | every training row is predicted exactly once, by models that never saw its patient | yes |  |
| f18 | both classes occur in the training and the held-out part of every meta fold | yes |  |
| f18 | meta-learner refitted on separately computed, index-aligned out-of-fold predictions gives the same coefficients | yes | max difference 0.0e+00 |
| f13 | classes are [0, 1] in the stack, the meta-learner and every base learner | yes |  |
| f13 | meta-features are the base learners' P(class 1), in the order rf, xgb, svm | yes |  |
| f13 | every training row is predicted exactly once, by models that never saw its patient | yes |  |
| f13 | both classes occur in the training and the held-out part of every meta fold | yes |  |
| f13 | meta-learner refitted on separately computed, index-aligned out-of-fold predictions gives the same coefficients | yes | max difference 0.0e+00 |


### Stacking audit: AUC per fold on held-out patients

Source: `results/stacking_audit_folds.csv`

| features | fold | n_patients | train_class0 | train_class1 | heldout_class0 | heldout_class1 | auc_rf | auc_xgb | auc_svm | auc_stack | coef_rf | coef_xgb | coef_svm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f18 | 0 | 8.0000 | 2064.0000 | 1723.0000 | 609.0000 | 304.0000 | 0.4490 | 0.4623 | 0.5425 |  |  |  |  |
| f18 | 1 | 8.0000 | 2448.0000 | 1340.0000 | 225.0000 | 687.0000 | 0.2780 | 0.3563 | 0.2774 |  |  |  |  |
| f18 | 2 | 9.0000 | 2008.0000 | 1709.0000 | 665.0000 | 318.0000 | 0.2248 | 0.1931 | 0.4666 |  |  |  |  |
| f18 | 3 | 8.0000 | 2079.0000 | 1709.0000 | 594.0000 | 318.0000 | 0.3644 | 0.3573 | 0.4343 |  |  |  |  |
| f18 | 4 | 9.0000 | 2093.0000 | 1627.0000 | 580.0000 | 400.0000 | 0.2486 | 0.2577 | 0.5289 |  |  |  |  |
| f18 | pooled | 42.0000 |  |  | 2673.0000 | 2027.0000 | 0.3290 | 0.3504 | 0.3841 |  |  |  |  |
| f13 | 0 | 8.0000 | 2064.0000 | 1723.0000 | 609.0000 | 304.0000 | 0.3729 | 0.3948 | 0.5217 |  |  |  |  |
| f13 | 1 | 8.0000 | 2448.0000 | 1340.0000 | 225.0000 | 687.0000 | 0.3925 | 0.4001 | 0.2971 |  |  |  |  |
| f13 | 2 | 9.0000 | 2008.0000 | 1709.0000 | 665.0000 | 318.0000 | 0.5879 | 0.5480 | 0.5941 |  |  |  |  |
| f13 | 3 | 8.0000 | 2079.0000 | 1709.0000 | 594.0000 | 318.0000 | 0.5517 | 0.5454 | 0.4748 |  |  |  |  |
| f13 | 4 | 9.0000 | 2093.0000 | 1627.0000 | 580.0000 | 400.0000 | 0.4502 | 0.4421 | 0.4951 |  |  |  |  |
| f13 | pooled | 42.0000 |  |  | 2673.0000 | 2027.0000 | 0.4563 | 0.4597 | 0.3774 |  |  |  |  |
| f18 | outer 0: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.4917 | -0.9009 | -1.0184 | 0.3691 |
| f18 | outer 1: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.4142 | -5.2842 | 2.0807 | 1.8639 |
| f18 | outer 2: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.3795 | -4.0662 | -2.3290 | 6.2228 |
| f18 | outer 3: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.3539 | -0.5856 | -1.6456 | 1.1395 |
| f18 | outer 4: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.6450 | -3.7007 | 0.5483 | 2.6737 |
| f18 | outer mean: whole stack on unseen patients |  |  |  |  |  |  |  |  | 0.4569 |  |  |  |


### Stacking audit: meta-learner coefficients and controls

Source: `results/stacking_audit_meta.csv`

| features | variant | auc_ran | coef_rf | coef_xgb | coef_svm | intercept | auc_sak | auc_oxf |
|---|---|---|---|---|---|---|---|---|
| f18 | base learner alone: rf | 0.9473 |  |  |  |  |  |  |
| f18 | base learner alone: xgb | 0.9667 |  |  |  |  |  |  |
| f18 | base learner alone: svm | 0.6160 |  |  |  |  |  |  |
| f18 | as reported: meta-learner on patient-disjoint folds | 0.0445 | -1.2809 | -0.9832 | -1.6367 | 1.4404 |  |  |
| f18 | control: same bases, meta-learner on row-level folds | 0.9645 | 3.3682 | 5.0901 | -1.0733 | -3.8785 |  |  |
| f18 | control: mean of the three base probabilities | 0.9589 | 0.3333 | 0.3333 | 0.3333 | 0.0000 |  |  |
| f18 | control: meta-learner weights constrained to be >= 0 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | -0.2766 |  |  |
| f18 | control: planted label that carries over between patients (scored on that label) | 0.8024 | 2.2836 | 0.5775 | 2.2359 | -2.5518 |  |  |
| f13 | base learner alone: rf | 0.7186 |  |  |  |  | 0.5864 | 0.6338 |
| f13 | base learner alone: xgb | 0.7184 |  |  |  |  | 0.5568 | 0.6147 |
| f13 | base learner alone: svm | 0.5785 |  |  |  |  | 0.6908 | 0.7037 |
| f13 | as reported: meta-learner on patient-disjoint folds | 0.2759 | -0.5562 | -0.1257 | -2.1380 | 0.9691 | 0.3329 | 0.3459 |
| f13 | control: same bases, meta-learner on row-level folds | 0.7277 | 3.3357 | 1.0308 | 0.1849 | -2.2519 | 0.5654 | 0.6294 |
| f13 | control: mean of the three base probabilities | 0.7264 | 0.3333 | 0.3333 | 0.3333 | 0.0000 | 0.5717 | 0.6297 |
| f13 | control: meta-learner weights constrained to be >= 0 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | -0.2766 | 0.5000 | 0.5000 |
| f13 | control: planted label that carries over between patients (scored on that label) | 0.8048 | 2.5088 | 0.0923 | 2.3977 | -2.4995 |  |  |


### Stacking audit: every combination of base-learner settings

Source: `results/stacking_audit_grid.csv`

| features | n_combinations | share_all_three_weights_negative | share_any_weight_positive | auc_ran_median | auc_ran_min | auc_ran_max | auc_ran_share_below_0.5 | auc_sak_median | auc_sak_min | auc_sak_max | auc_sak_share_below_0.5 | auc_oxf_median | auc_oxf_min | auc_oxf_max | auc_oxf_share_below_0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f18 | 15552 | 0.4172 | 0.5828 | 0.0503 | 0.0316 | 0.3840 | 1.0000 |  |  |  |  |  |  |  |  |
| f13 | 15552 | 0.1587 | 0.8413 |  |  |  |  | 0.3220 | 0.2368 | 0.4813 | 1.0000 | 0.2874 | 0.2052 | 0.3627 | 1.0000 |


### Secondary: best adapted vs best unadapted

Source: `results/primary_lead_claim.csv`

| tuning | corpus | n_subjects | n_recordings | n_boot_valid | test | model_a | model_b | auc_a | auc_b | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| patient-grouped | Sakar | 252 | 756 | 1000 | best adapted vs best unadapted (chosen on the full corpus) | cc_coral | svm | 0.7166 | 0.6908 | 0.0258 | 0.0061 | 0.0475 | 0.0140 |
| patient-grouped | Sakar | 252 | 756 | 1000 | same, best models re-chosen in every resample | best adapted | best unadapted | 0.7166 | 0.6908 | 0.0258 | 0.0056 | 0.0477 | 0.0120 |
| patient-grouped | Oxford | 32 | 195 | 999 | best adapted vs best unadapted (chosen on the full corpus) | dann | logreg | 0.6857 | 0.7653 | -0.0796 | -0.2278 | 0.0692 | 0.3000 |
| patient-grouped | Oxford | 32 | 195 | 999 | same, best models re-chosen in every resample | best adapted | best unadapted | 0.6857 | 0.7653 | -0.0796 | -0.2004 | 0.0465 | 0.3120 |
| row-level | Sakar | 252 | 756 | 1000 | best adapted vs best unadapted (chosen on the full corpus) | dann | logreg | 0.6875 | 0.7242 | -0.0366 | -0.0901 | 0.0146 | 0.1998 |
| row-level | Sakar | 252 | 756 | 1000 | same, best models re-chosen in every resample | best adapted | best unadapted | 0.6875 | 0.7242 | -0.0366 | -0.0896 | 0.0146 | 0.1998 |
| row-level | Oxford | 32 | 195 | 999 | best adapted vs best unadapted (chosen on the full corpus) | dann | svm | 0.6857 | 0.7222 | -0.0365 | -0.2087 | 0.1128 | 0.6240 |
| row-level | Oxford | 32 | 195 | 999 | same, best models re-chosen in every resample | best adapted | best unadapted | 0.6857 | 0.7222 | -0.0365 | -0.1119 | 0.1144 | 0.8200 |


### Table III

Source: `results/tables/primary_table3_internal.csv`

| Learner | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.5864 | 0.3077 | 0.6087 |
| SVM (RBF) | 0.5804 | 0.1878 | 0.6160 |
| Random Forest | 0.8791 | 0.8621 | 0.9464 |
| XGBoost | 0.9089 | 0.8976 | 0.9667 |
| Stacking | 0.1089 | 0.0187 | 0.0445 |


### Table III, UPDRS scores kept

Source: `results/primary_with_updrs.csv`

| model | features | accuracy | f1 | roc_auc | inner_cv_auc | params |
|---|---|---|---|---|---|---|
| xgb | f18 + motor_UPDRS + total_UPDRS | 1.0000 | 1.0000 | 1.0000 | 1.0000 | {'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} |


### Table IV

Source: `results/tables/primary_table4_groupkfold.csv`

| Learner | Random-split AUC | GroupKFold AUC | SD over folds | Drop | Permutation p |
|---|---|---|---|---|---|
| Logistic Regression | 0.6087 | 0.4250 | 0.0797 | 0.1837 | 0.5135 |
| SVM (RBF) | 0.6160 | 0.3746 | 0.0647 | 0.2414 | 0.2178 |
| Random Forest | 0.9464 | 0.4096 | 0.1463 | 0.5368 | 0.3676 |
| XGBoost | 0.9667 | 0.4138 | 0.1224 | 0.5529 | 0.4535 |


### Table IV per fold

Source: `results/primary_groupkfold_folds.csv`

| fold | model | n_test_subjects | n_test | test_prevalence | auc | params |
|---|---|---|---|---|---|---|
| 0 | logreg | 8 | 1137 | 0.7071 | 0.4418 | {'clf__C': 0.001} |
| 1 | logreg | 9 | 1233 | 0.3528 | 0.2835 | {'clf__C': 100} |
| 2 | logreg | 8 | 1139 | 0.3222 | 0.4310 | {'clf__C': 0.001} |
| 3 | logreg | 8 | 1139 | 0.5584 | 0.5311 | {'clf__C': 0.001} |
| 4 | logreg | 9 | 1227 | 0.2380 | 0.4379 | {'clf__C': 0.001} |
| 0 | svm | 8 | 1137 | 0.7071 | 0.4171 | {'clf__C': 100, 'clf__gamma': 'scale'} |
| 1 | svm | 9 | 1233 | 0.3528 | 0.3921 | {'clf__C': 0.1, 'clf__gamma': 0.001} |
| 2 | svm | 8 | 1139 | 0.3222 | 0.4139 | {'clf__C': 1, 'clf__gamma': 0.001} |
| 3 | svm | 8 | 1139 | 0.5584 | 0.4035 | {'clf__C': 1, 'clf__gamma': 0.001} |
| 4 | svm | 9 | 1227 | 0.2380 | 0.2465 | {'clf__C': 0.1, 'clf__gamma': 'scale'} |
| 0 | rf | 8 | 1137 | 0.7071 | 0.4404 | {'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 100} |
| 1 | rf | 9 | 1233 | 0.3528 | 0.4243 | {'max_depth': None, 'min_samples_split': 2, 'n_estimators': 100} |
| 2 | rf | 8 | 1139 | 0.3222 | 0.5077 | {'max_depth': 10, 'min_samples_split': 10, 'n_estimators': 100} |
| 3 | rf | 8 | 1139 | 0.5584 | 0.5450 | {'max_depth': 10, 'min_samples_split': 10, 'n_estimators': 100} |
| 4 | rf | 9 | 1227 | 0.2380 | 0.1304 | {'max_depth': None, 'min_samples_split': 10, 'n_estimators': 100} |
| 0 | xgb | 8 | 1137 | 0.7071 | 0.4684 | {'learning_rate': 0.3, 'max_depth': 5, 'n_estimators': 300, 'subsample': 0.8} |
| 1 | xgb | 9 | 1233 | 0.3528 | 0.3063 | {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} |
| 2 | xgb | 8 | 1139 | 0.3222 | 0.4712 | {'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} |
| 3 | xgb | 8 | 1139 | 0.5584 | 0.5804 | {'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} |
| 4 | xgb | 9 | 1227 | 0.2380 | 0.2426 | {'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 200, 'subsample': 0.8} |


### Permutation test of the GroupKFold AUC

Source: `results/primary_groupkfold_permutation.csv`

| learner | statistic | groupkfold_auc_table4 | observed_in_test | score | n_perm | null_mean | null_sd | null_q025 | null_q975 | p_upper_null_ge_obs | p_lower_null_le_obs | p_two_sided | settings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | mean fold AUC, GroupKFold(5) | 0.4250 | 0.4250 | predict_proba | 1000 | 0.4994 | 0.1061 | 0.2894 | 0.6962 | 0.7443 | 0.2567 | 0.5135 | per-fold settings from the nested search on the real labels, not re-tuned per permutation |
| svm | mean fold AUC, GroupKFold(5) | 0.3746 | 0.3746 | decision_function | 1000 | 0.4967 | 0.0955 | 0.3146 | 0.6815 | 0.8921 | 0.1089 | 0.2178 | per-fold settings from the nested search on the real labels, not re-tuned per permutation |
| rf | mean fold AUC, GroupKFold(5) | 0.4096 | 0.4096 | predict_proba | 1000 | 0.4986 | 0.0971 | 0.3177 | 0.6987 | 0.8172 | 0.1838 | 0.3676 | per-fold settings from the nested search on the real labels, not re-tuned per permutation |
| xgb | mean fold AUC, GroupKFold(5) | 0.4138 | 0.4205 | predict_proba | 1000 | 0.5001 | 0.1042 | 0.3028 | 0.7106 | 0.7742 | 0.2268 | 0.4535 | per-fold settings from the nested search on the real labels, not re-tuned per permutation |


### Table V

Source: `results/tables/primary_table5_cross_corpus.csv`

| Learner | Sakar AUC | Oxford AUC |
|---|---|---|
| Logistic Regression | 0.6789 | 0.7653 |
| SVM (RBF) | 0.6908 | 0.7037 |
| Random Forest | 0.5968 | 0.6382 |
| XGBoost | 0.5568 | 0.6147 |
| Stacking | 0.3329 | 0.3459 |


### Table VI (calibration)

Source: `results/tables/primary_table6_calibration.csv`

| Learner | Brier UCI | Brier Sakar | Sakar/UCI | Prev.-only Sakar | BSS Sakar | Brier Oxford | Prev.-only Oxford | ECE UCI | ECE Sakar |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.2425 | 0.2424 | 0.9994 | 0.1895 | -0.2793 | 0.2841 | 0.1856 | 0.0293 | 0.2492 |
| SVM (RBF) | 0.2450 | 0.2594 | 1.0590 | 0.1895 | -0.3691 | 0.2865 | 0.1856 | 0.0058 | 0.2731 |
| Random Forest | 0.2095 | 0.2261 | 1.0797 | 0.1895 | -0.1936 | 0.3116 | 0.1856 | 0.0222 | 0.1928 |
| XGBoost | 0.2441 | 0.2919 | 1.1958 | 0.1895 | -0.5406 | 0.4315 | 0.1856 | 0.1654 | 0.2636 |
| Stacking | 0.2616 | 0.3232 | 1.2355 | 0.1895 | -0.7059 | 0.2893 | 0.1856 | 0.1231 | 0.3560 |


### Calibration, all corpora

Source: `results/primary_calibration.csv`

| model | features | corpus | n | prevalence | auc | auc_isotonic | brier_raw | brier_isotonic | ece_raw_draft_bins | ece_raw | ece_isotonic | brier_prevalence_only_target | brier_prevalence_only_uci_train | bss_raw_vs_target_prevalence | bss_isotonic_vs_target_prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | f13 | UCI test | 1175 | 0.4315 | 0.5770 | 0.5018 | 0.2425 | 0.2457 | 0.0293 | 0.0293 | 0.0063 | 0.2453 | 0.2453 | 0.0113 | -0.0017 |
| logreg | f13 | Sakar | 756 | 0.7460 | 0.6789 | 0.5507 | 0.2424 | 0.2804 | 0.2492 | 0.2492 | 0.3070 | 0.1895 | 0.2885 | -0.2793 | -0.4798 |
| logreg | f13 | Oxford | 195 | 0.7538 | 0.7653 | 0.5034 | 0.2841 | 0.2924 | 0.3306 | 0.3306 | 0.3271 | 0.1856 | 0.2896 | -0.5309 | -0.5758 |
| svm | f13 | UCI test | 1175 | 0.4315 | 0.5785 | 0.5002 | 0.2450 | 0.2453 | 0.0058 | 0.0058 | 0.0047 | 0.2453 | 0.2453 | 0.0014 | -1.150e-04 |
| svm | f13 | Sakar | 756 | 0.7460 | 0.6908 | 0.5009 | 0.2594 | 0.2913 | 0.2731 | 0.2731 | 0.3193 | 0.1895 | 0.2885 | -0.3691 | -0.5377 |
| svm | f13 | Oxford | 195 | 0.7538 | 0.7037 | 0.5000 | 0.2865 | 0.2926 | 0.3245 | 0.3245 | 0.3272 | 0.1856 | 0.2896 | -0.5439 | -0.5769 |
| rf | f13 | UCI test | 1175 | 0.4315 | 0.7213 | 0.5000 | 0.2095 | 0.2453 | 0.0222 | 0.0222 | 2.128e-04 | 0.2453 | 0.2453 | 0.1461 | -1.845e-07 |
| rf | f13 | Sakar | 756 | 0.7460 | 0.5968 | 0.5000 | 0.2261 | 0.2885 | 0.1928 | 0.1928 | 0.3148 | 0.1895 | 0.2885 | -0.1936 | -0.5229 |
| rf | f13 | Oxford | 195 | 0.7538 | 0.6382 | 0.5000 | 0.3116 | 0.2896 | 0.3588 | 0.3588 | 0.3226 | 0.1856 | 0.2896 | -0.6790 | -0.5607 |
| xgb | f13 | UCI test | 1175 | 0.4315 | 0.7184 | 0.5007 | 0.2441 | 0.2453 | 0.1654 | 0.1654 | 8.031e-04 | 0.2453 | 0.2453 | 0.0049 | 1.577e-04 |
| xgb | f13 | Sakar | 756 | 0.7460 | 0.5568 | 0.5026 | 0.2919 | 0.2884 | 0.2636 | 0.2636 | 0.3157 | 0.1895 | 0.2885 | -0.5406 | -0.5223 |
| xgb | f13 | Oxford | 195 | 0.7538 | 0.6147 | 0.5000 | 0.4315 | 0.2896 | 0.4467 | 0.4467 | 0.3225 | 0.1856 | 0.2896 | -1.3253 | -0.5604 |
| stack | f13 | UCI test | 1175 | 0.4315 | 0.2759 | 0.4998 | 0.2616 | 0.2453 | 0.1231 | 0.1231 | 0.0037 | 0.2453 | 0.2453 | -0.0664 | -1.671e-04 |
| stack | f13 | Sakar | 756 | 0.7460 | 0.3329 | 0.5023 | 0.3232 | 0.2875 | 0.3560 | 0.3560 | 0.3131 | 0.1895 | 0.2885 | -0.7059 | -0.5173 |
| stack | f13 | Oxford | 195 | 0.7538 | 0.3459 | 0.4966 | 0.2893 | 0.2879 | 0.3056 | 0.3056 | 0.3196 | 0.1856 | 0.2896 | -0.5592 | -0.5513 |
| xgb | f18 | UCI test | 1175 | 0.4315 | 0.9667 |  | 0.0677 |  | 0.0242 | 0.0242 |  | 0.2453 | 0.2453 | 0.7238 |  |


### Table VII (Sakar) and the same on Oxford, incl. uncentred ablation

Source: `results/primary_adaptation.csv`

| corpus | model | Method | covariance | acc | f1 | auc | sens | spec | bal |
|---|---|---|---|---|---|---|---|---|---|
| Sakar | logreg | Logistic Regression, unadapted |  | 0.5278 | 0.5863 | 0.6789 | 0.4486 | 0.7604 | 0.6045 |
| Sakar | svm | SVM (RBF), unadapted |  | 0.4153 | 0.3929 | 0.6908 | 0.2535 | 0.8906 | 0.5721 |
| Sakar | rf | Random Forest, unadapted |  | 0.6257 | 0.7338 | 0.5968 | 0.6915 | 0.4323 | 0.5619 |
| Sakar | xgb | XGBoost, unadapted |  | 0.6362 | 0.7652 | 0.5568 | 0.7943 | 0.1719 | 0.4831 |
| Sakar | stack | Stacking, unadapted |  | 0.2526 | 0.0000 | 0.3329 | 0.0000 | 0.9948 | 0.4974 |
| Sakar | coral | CORAL | mean-centred (Algorithm 1) | 0.3082 | 0.1659 | 0.6845 | 0.0922 | 0.9427 | 0.5175 |
| Sakar | cc_coral | CC-CORAL | mean-centred (Algorithm 1) | 0.4630 | 0.4781 | 0.7166 | 0.3298 | 0.8542 | 0.5920 |
| Sakar | dann | DANN (mean of seeds) |  | 0.5101 | 0.5470 | 0.6569 | 0.4025 | 0.8264 | 0.6144 |
| Sakar | dann | DANN seed 42 |  | 0.4722 | 0.5068 | 0.6000 | 0.3635 | 0.7917 | 0.5776 |
| Sakar | dann | DANN seed 123 |  | 0.4775 | 0.4916 | 0.6662 | 0.3387 | 0.8854 | 0.6120 |
| Sakar | dann | DANN seed 456 |  | 0.5807 | 0.6426 | 0.7046 | 0.5053 | 0.8021 | 0.6537 |
| Sakar | coral | CORAL (uncentred ablation) | uncentred | 0.3347 | 0.2273 | 0.6951 | 0.1312 | 0.9323 | 0.5317 |
| Sakar | cc_coral | CC-CORAL (uncentred ablation) | uncentred | 0.4550 | 0.4649 | 0.7070 | 0.3174 | 0.8594 | 0.5884 |
| Oxford | logreg | Logistic Regression, unadapted |  | 0.3128 | 0.1625 | 0.7653 | 0.0884 | 1.0000 | 0.5442 |
| Oxford | svm | SVM (RBF), unadapted |  | 0.2872 | 0.1032 | 0.7037 | 0.0544 | 1.0000 | 0.5272 |
| Oxford | rf | Random Forest, unadapted |  | 0.4359 | 0.4388 | 0.6382 | 0.2925 | 0.8750 | 0.5838 |
| Oxford | xgb | XGBoost, unadapted |  | 0.4564 | 0.4904 | 0.6147 | 0.3469 | 0.7917 | 0.5693 |
| Oxford | stack | Stacking, unadapted |  | 0.2718 | 0.1013 | 0.3459 | 0.0544 | 0.9375 | 0.4960 |
| Oxford | coral | CORAL | mean-centred (Algorithm 1) | 0.3026 | 0.1392 | 0.6484 | 0.0748 | 1.0000 | 0.5374 |
| Oxford | cc_coral | CC-CORAL | mean-centred (Algorithm 1) | 0.3949 | 0.3444 | 0.6508 | 0.2109 | 0.9583 | 0.5846 |
| Oxford | dann | DANN (mean of seeds) |  | 0.4530 | 0.4365 | 0.6857 | 0.2812 | 0.9792 | 0.6302 |
| Oxford | dann | DANN seed 42 |  | 0.4615 | 0.4503 | 0.6437 | 0.2925 | 0.9792 | 0.6358 |
| Oxford | dann | DANN seed 123 |  | 0.4462 | 0.4316 | 0.7078 | 0.2789 | 0.9583 | 0.6186 |
| Oxford | dann | DANN seed 456 |  | 0.4513 | 0.4278 | 0.7056 | 0.2721 | 1.0000 | 0.6361 |
| Oxford | coral | CORAL (uncentred ablation) | uncentred | 0.3077 | 0.1509 | 0.6515 | 0.0816 | 1.0000 | 0.5408 |
| Oxford | cc_coral | CC-CORAL (uncentred ablation) | uncentred | 0.3897 | 0.3352 | 0.6716 | 0.2041 | 0.9583 | 0.5812 |


### DANN settings: AUC on held-out UCI patients

Source: `results/primary_dann_tuning.csv`

| target | grl_final | lr | mean_auc_heldout_uci_patients | fold0 | fold1 | fold2 | fold3 | fold4 | selected |
|---|---|---|---|---|---|---|---|---|---|
| Sakar | 0.5000 | 5.000e-04 | 0.4727 | 0.3759 | 0.3608 | 0.6005 | 0.5744 | 0.4521 | no |
| Sakar | 0.5000 | 0.0010 | 0.4663 | 0.3927 | 0.3579 | 0.6132 | 0.5498 | 0.4179 | no |
| Sakar | 1.0000 | 5.000e-04 | 0.4706 | 0.4026 | 0.3684 | 0.6135 | 0.5390 | 0.4295 | no |
| Sakar | 1.0000 | 0.0010 | 0.4545 | 0.3645 | 0.3704 | 0.5852 | 0.5680 | 0.3841 | no |
| Sakar | 2.0000 | 5.000e-04 | 0.4540 | 0.3837 | 0.3731 | 0.5666 | 0.5573 | 0.3893 | no |
| Sakar | 2.0000 | 0.0010 | 0.4787 | 0.3898 | 0.3831 | 0.5851 | 0.5641 | 0.4715 | yes |
| Oxford | 0.5000 | 5.000e-04 | 0.4725 | 0.3919 | 0.3670 | 0.6714 | 0.5287 | 0.4036 | no |
| Oxford | 0.5000 | 0.0010 | 0.4981 | 0.5092 | 0.3647 | 0.6341 | 0.5699 | 0.4126 | no |
| Oxford | 1.0000 | 5.000e-04 | 0.4983 | 0.4163 | 0.3814 | 0.6687 | 0.5547 | 0.4707 | yes |
| Oxford | 1.0000 | 0.0010 | 0.4923 | 0.4591 | 0.3878 | 0.6425 | 0.5371 | 0.4349 | no |
| Oxford | 2.0000 | 5.000e-04 | 0.4849 | 0.4198 | 0.3774 | 0.6517 | 0.5465 | 0.4290 | no |
| Oxford | 2.0000 | 0.0010 | 0.4910 | 0.5037 | 0.3772 | 0.6424 | 0.5194 | 0.4123 | no |


### CC-CORAL: main and secondary comparison

Source: `results/primary_cc_coral.csv`

| tuning | corpus | n_subjects | n_recordings | n_boot_valid | role | model_a | model_b | auc_a | auc_b | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p | covariance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| patient-grouped | Sakar | 252 | 756 | 1000 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.7166 | 0.6845 | 0.0321 | 0.0077 | 0.0593 | 0.0160 | mean-centred (Algorithm 1) |
| patient-grouped | Sakar | 252 | 756 | 1000 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.7166 | 0.6908 | 0.0258 | 0.0061 | 0.0475 | 0.0140 | mean-centred (Algorithm 1) |
| patient-grouped | Oxford | 32 | 195 | 999 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.6508 | 0.6484 | 0.0024 | -0.0665 | 0.0699 | 0.9220 | mean-centred (Algorithm 1) |
| patient-grouped | Oxford | 32 | 195 | 999 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.6508 | 0.7037 | -0.0529 | -0.1305 | 0.0293 | 0.2140 | mean-centred (Algorithm 1) |
| patient-grouped | Sakar | 252 | 756 | 1000 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.7070 | 0.6951 | 0.0119 | 1.882e-04 | 0.0246 | 0.0460 | uncentred |
| patient-grouped | Sakar | 252 | 756 | 1000 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.7070 | 0.6908 | 0.0162 | -5.004e-04 | 0.0351 | 0.0639 | uncentred |
| patient-grouped | Oxford | 32 | 195 | 999 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.6716 | 0.6515 | 0.0201 | -0.0486 | 0.0942 | 0.5640 | uncentred |
| patient-grouped | Oxford | 32 | 195 | 999 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.6716 | 0.7037 | -0.0320 | -0.0950 | 0.0393 | 0.3480 | uncentred |


### All pairwise AUC tests

Source: `results/primary_auc_tests.csv`

| tuning | corpus | n_subjects | n_recordings | n_boot_valid | role | model_a | model_b | auc_a | auc_b | delta_auc | cboot_ci_lo | cboot_ci_hi | cboot_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | cc_coral | 0.6569 | 0.7166 | -0.0597 | -0.1186 | -0.0014 | 0.0519 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | coral | 0.6569 | 0.6845 | -0.0275 | -0.0881 | 0.0320 | 0.3636 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | stack | 0.6569 | 0.3329 | 0.3240 | 0.2176 | 0.4280 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | xgb | 0.6569 | 0.5568 | 0.1001 | 0.0450 | 0.1587 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | rf | 0.6569 | 0.5968 | 0.0602 | 0.0080 | 0.1188 | 0.0280 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | svm | 0.6569 | 0.6908 | -0.0338 | -0.0986 | 0.0329 | 0.2957 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | dann | logreg | 0.6569 | 0.6789 | -0.0219 | -0.0900 | 0.0465 | 0.4955 |
| patient-grouped | Sakar | 252 | 756 | 1000 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.7166 | 0.6845 | 0.0321 | 0.0077 | 0.0593 | 0.0160 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | cc_coral | stack | 0.7166 | 0.3329 | 0.3837 | 0.2467 | 0.5137 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | cc_coral | xgb | 0.7166 | 0.5568 | 0.1598 | 0.0800 | 0.2421 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | cc_coral | rf | 0.7166 | 0.5968 | 0.1198 | 0.0511 | 0.1888 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.7166 | 0.6908 | 0.0258 | 0.0061 | 0.0475 | 0.0140 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | cc_coral | logreg | 0.7166 | 0.6789 | 0.0377 | 0.0128 | 0.0605 | 0.0080 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | coral | stack | 0.6845 | 0.3329 | 0.3516 | 0.2242 | 0.4782 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | coral | xgb | 0.6845 | 0.5568 | 0.1277 | 0.0467 | 0.2110 | 0.0040 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | coral | rf | 0.6845 | 0.5968 | 0.0877 | 0.0165 | 0.1635 | 0.0200 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | coral | svm | 0.6845 | 0.6908 | -0.0063 | -0.0260 | 0.0129 | 0.5115 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | coral | logreg | 0.6845 | 0.6789 | 0.0056 | -0.0231 | 0.0331 | 0.7013 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | stack | xgb | 0.3329 | 0.5568 | -0.2239 | -0.3321 | -0.1137 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | stack | rf | 0.3329 | 0.5968 | -0.2639 | -0.3826 | -0.1457 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | stack | svm | 0.3329 | 0.6908 | -0.3579 | -0.4899 | -0.2249 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | stack | logreg | 0.3329 | 0.6789 | -0.3460 | -0.4761 | -0.2113 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | xgb | rf | 0.5568 | 0.5968 | -0.0400 | -0.0888 | 0.0090 | 0.1039 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | xgb | svm | 0.5568 | 0.6908 | -0.1340 | -0.2196 | -0.0498 | 0.0020 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | xgb | logreg | 0.5568 | 0.6789 | -0.1221 | -0.2057 | -0.0411 | 0.0100 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | rf | svm | 0.5968 | 0.6908 | -0.0940 | -0.1665 | -0.0245 | 0.0100 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | rf | logreg | 0.5968 | 0.6789 | -0.0821 | -0.1524 | -0.0127 | 0.0240 |
| patient-grouped | Sakar | 252 | 756 | 1000 |  | svm | logreg | 0.6908 | 0.6789 | 0.0119 | -0.0018 | 0.0255 | 0.1019 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | cc_coral | 0.6857 | 0.6508 | 0.0349 | -0.1268 | 0.1973 | 0.6740 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | coral | 0.6857 | 0.6484 | 0.0373 | -0.1259 | 0.2131 | 0.6700 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | stack | 0.6857 | 0.3459 | 0.3398 | 0.0409 | 0.5884 | 0.0280 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | xgb | 0.6857 | 0.6147 | 0.0711 | -0.0187 | 0.1655 | 0.1300 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | rf | 0.6857 | 0.6382 | 0.0475 | -0.0711 | 0.1741 | 0.4580 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | svm | 0.6857 | 0.7037 | -0.0180 | -0.1573 | 0.1372 | 0.8160 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | dann | logreg | 0.6857 | 0.7653 | -0.0796 | -0.2278 | 0.0692 | 0.3000 |
| patient-grouped | Oxford | 32 | 195 | 999 | secondary: CC-CORAL vs raw CORAL | cc_coral | coral | 0.6508 | 0.6484 | 0.0024 | -0.0665 | 0.0699 | 0.9220 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | cc_coral | stack | 0.6508 | 0.3459 | 0.3048 | 0.0132 | 0.5578 | 0.0420 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | cc_coral | xgb | 0.6508 | 0.6147 | 0.0361 | -0.1487 | 0.2512 | 0.7980 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | cc_coral | rf | 0.6508 | 0.6382 | 0.0126 | -0.1661 | 0.2057 | 0.9680 |
| patient-grouped | Oxford | 32 | 195 | 999 | main: CC-CORAL vs same learner unadapted | cc_coral | svm | 0.6508 | 0.7037 | -0.0529 | -0.1305 | 0.0293 | 0.2140 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | cc_coral | logreg | 0.6508 | 0.7653 | -0.1145 | -0.2879 | 0.0834 | 0.2040 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | coral | stack | 0.6484 | 0.3459 | 0.3024 | 0.0260 | 0.5380 | 0.0340 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | coral | xgb | 0.6484 | 0.6147 | 0.0337 | -0.1647 | 0.2450 | 0.7940 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | coral | rf | 0.6484 | 0.6382 | 0.0102 | -0.1881 | 0.2002 | 0.9500 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | coral | svm | 0.6484 | 0.7037 | -0.0553 | -0.1280 | 0.0115 | 0.1000 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | coral | logreg | 0.6484 | 0.7653 | -0.1169 | -0.2979 | 0.0691 | 0.2100 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | stack | xgb | 0.3459 | 0.6147 | -0.2687 | -0.5573 | 0.0482 | 0.0920 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | stack | rf | 0.3459 | 0.6382 | -0.2922 | -0.5854 | 0.0252 | 0.0680 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | stack | svm | 0.3459 | 0.7037 | -0.3577 | -0.6081 | -0.0688 | 0.0180 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | stack | logreg | 0.3459 | 0.7653 | -0.4194 | -0.6741 | -0.1174 | 0.0120 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | xgb | rf | 0.6147 | 0.6382 | -0.0235 | -0.1325 | 0.0762 | 0.6340 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | xgb | svm | 0.6147 | 0.7037 | -0.0890 | -0.2795 | 0.0975 | 0.3860 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | xgb | logreg | 0.6147 | 0.7653 | -0.1507 | -0.3114 | 0.0076 | 0.0680 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | rf | svm | 0.6382 | 0.7037 | -0.0655 | -0.2428 | 0.1157 | 0.5160 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | rf | logreg | 0.6382 | 0.7653 | -0.1271 | -0.2582 | 0.0090 | 0.0760 |
| patient-grouped | Oxford | 32 | 195 | 999 |  | svm | logreg | 0.7037 | 0.7653 | -0.0616 | -0.2055 | 0.0835 | 0.3880 |


### AUC with interval per model

Source: `results/primary_auc_models.csv`

| tuning | corpus | n_subjects | n_recordings | n_boot_valid | model | adapted | auc | cboot_ci_lo | cboot_ci_hi |
|---|---|---|---|---|---|---|---|---|---|
| patient-grouped | Sakar | 252 | 756 | 1000 | logreg | no | 0.6789 | 0.6055 | 0.7484 |
| patient-grouped | Sakar | 252 | 756 | 1000 | svm | no | 0.6908 | 0.6147 | 0.7608 |
| patient-grouped | Sakar | 252 | 756 | 1000 | rf | no | 0.5968 | 0.5389 | 0.6561 |
| patient-grouped | Sakar | 252 | 756 | 1000 | xgb | no | 0.5568 | 0.5023 | 0.6127 |
| patient-grouped | Sakar | 252 | 756 | 1000 | stack | no | 0.3329 | 0.2645 | 0.4018 |
| patient-grouped | Sakar | 252 | 756 | 1000 | coral | yes | 0.6845 | 0.6161 | 0.7504 |
| patient-grouped | Sakar | 252 | 756 | 1000 | cc_coral | yes | 0.7166 | 0.6433 | 0.7839 |
| patient-grouped | Sakar | 252 | 756 | 1000 | dann | yes | 0.6569 | 0.6070 | 0.7051 |
| patient-grouped | Oxford | 32 | 195 | 999 | logreg | no | 0.7653 | 0.5883 | 0.9066 |
| patient-grouped | Oxford | 32 | 195 | 999 | svm | no | 0.7037 | 0.5222 | 0.8562 |
| patient-grouped | Oxford | 32 | 195 | 999 | rf | no | 0.6382 | 0.4734 | 0.7957 |
| patient-grouped | Oxford | 32 | 195 | 999 | xgb | no | 0.6147 | 0.4458 | 0.7669 |
| patient-grouped | Oxford | 32 | 195 | 999 | stack | no | 0.3459 | 0.2023 | 0.5116 |
| patient-grouped | Oxford | 32 | 195 | 999 | coral | yes | 0.6484 | 0.4663 | 0.8063 |
| patient-grouped | Oxford | 32 | 195 | 999 | cc_coral | yes | 0.6508 | 0.4674 | 0.8192 |
| patient-grouped | Oxford | 32 | 195 | 999 | dann | yes | 0.6857 | 0.5355 | 0.8108 |


### Threshold experiment

Source: `results/primary_threshold.csv`

| uses_target_labels | model | rule | threshold | eval_set | f1 | precision | recall | specificity | bal_acc | acc | n_tune_subjects | n_tune_recordings | n_eval_subjects | n_eval_recordings | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no | logreg | default 0.5 | 0.5000 | 70% slice | 0.6016 | 0.8447 | 0.4672 | 0.7481 | 0.6077 | 0.5386 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | logreg | F1-max on 30% slice | 0.1000 | 70% slice | 0.8544 | 0.7458 | 1.0000 | 0.0000 | 0.5000 | 0.7458 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | logreg | Youden-max on 30% slice | 0.4600 | 70% slice | 0.7692 | 0.8261 | 0.7197 | 0.5556 | 0.6376 | 0.6780 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| no | svm | default 0.5 | 0.5000 | 70% slice | 0.4086 | 0.8898 | 0.2652 | 0.9037 | 0.5844 | 0.4275 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | svm | F1-max on 30% slice | 0.4200 | 70% slice | 0.8637 | 0.7601 | 1.0000 | 0.0741 | 0.5370 | 0.7646 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | svm | Youden-max on 30% slice | 0.4300 | 70% slice | 0.8235 | 0.8164 | 0.8308 | 0.4519 | 0.6413 | 0.7345 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| no | rf | default 0.5 | 0.5000 | 70% slice | 0.7394 | 0.7809 | 0.7020 | 0.4222 | 0.5621 | 0.6309 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | rf | F1-max on 30% slice | 0.1000 | 70% slice | 0.8553 | 0.7472 | 1.0000 | 0.0074 | 0.5037 | 0.7476 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | rf | Youden-max on 30% slice | 0.5800 | 70% slice | 0.5869 | 0.7965 | 0.4646 | 0.6519 | 0.5582 | 0.5122 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| no | xgb | default 0.5 | 0.5000 | 70% slice | 0.7555 | 0.7322 | 0.7803 | 0.1630 | 0.4716 | 0.6234 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | xgb | F1-max on 30% slice | 0.1000 | 70% slice | 0.8190 | 0.7418 | 0.9141 | 0.0667 | 0.4904 | 0.6987 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | xgb | Youden-max on 30% slice | 0.9000 | 70% slice | 0.6443 | 0.7621 | 0.5581 | 0.4889 | 0.5235 | 0.5405 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| no | stack | default 0.5 | 0.5000 | 70% slice | 0.0000 | 0.0000 | 0.0000 | 0.9926 | 0.4963 | 0.2524 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | stack | F1-max on 30% slice | 0.1000 | 70% slice | 0.8544 | 0.7458 | 1.0000 | 0.0000 | 0.5000 | 0.7458 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| yes | stack | Youden-max on 30% slice | 0.3400 | 70% slice | 0.8311 | 0.7421 | 0.9444 | 0.0370 | 0.4907 | 0.7137 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |


### Sensitivity: row-level tuning (appendix table)

Source: `results/tables/sensitivity_row_level_tuning.csv`

| Learner | random_row | random_grouped | gkf_row | gkf_grouped | sakar_row | sakar_grouped | oxford_row | oxford_grouped |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.6398 | 0.6087 | 0.3768 | 0.4250 | 0.7242 | 0.6789 | 0.6735 | 0.7653 |
| SVM (RBF) | 0.8958 | 0.6160 | 0.4013 | 0.3746 | 0.5459 | 0.6908 | 0.7222 | 0.7037 |
| Random Forest | 0.9493 | 0.9464 | 0.4286 | 0.4096 | 0.5719 | 0.5968 | 0.6474 | 0.6382 |
| XGBoost | 0.9719 | 0.9667 | 0.4776 | 0.4138 | 0.5824 | 0.5568 | 0.5988 | 0.6147 |
| Stacking | 0.9699 | 0.0445 |  |  | 0.5794 | 0.3329 | 0.6529 | 0.3459 |
| CORAL |  |  |  |  | 0.4320 | 0.6845 | 0.6379 | 0.6484 |
| CC-CORAL |  |  |  |  | 0.6216 | 0.7166 | 0.6211 | 0.6508 |
| DANN (settings fixed at lambda=1, lr=5e-4) |  |  |  |  | 0.6875 | 0.6569 | 0.6857 | 0.6857 |


### Target-label audit

Source: `results/target_label_audit.csv`

| no | where | target_labels_used_for | changes_model_score_or_rule | status |
|---|---|---|---|---|
| 1 | make_all.py draft_protocol, p1_auc_tests, p1_coral_centering; pdv_common.maybe_flip (code before 2026-12-23) | CORAL and CC-CORAL scores replaced by 1 - score when their AUC on the target labels was below 0.5 | yes: scores | removed; function deleted, raw scores reported everywhere |
| 2 | scripts/fixed_pipeline.py 561-563; scripts/cc_coral_and_stats.py 150-154 and 248 | same inversion in the original scripts (source of the July-2 draft's CORAL AUC) | yes: scores | original scripts left unchanged as a record; not used by the primary protocol |
| 3 | scripts/diagnostics.py 228-245 | AUC of inverted CORAL scores, printed as a diagnostic | no | original script left unchanged; not used |
| 4 | make_all.py draft_protocol (full-Sakar sweep); scripts/fixed_pipeline.py threshold_sweep; scripts/master_pipeline.py threshold_sweep | decision threshold t* that maximises F1 on all Sakar labels, scored on the same recordings | yes: decision rule | removed from the threshold experiment; value kept only in the comparison with the July-2 draft |
| 5 | make_all.py p1_threshold | t* (F1 and Youden) chosen on 30% of the Sakar subjects, scored on the other 70% | yes: decision rule only (scores and AUC unchanged) | kept as a separate experiment that is labelled as using target labels; every other table uses the fixed threshold 0.5 |
| 6 | make_all.py draft_protocol, Table VI draft rule; scripts/cc_coral_and_stats.py 549-575 | model with the lowest Sakar Brier score (or highest Sakar AUC) picked for the calibration comparison | yes: model selection | not used by the primary protocol (Table VI scores the same models on every corpus) |
| 7 | grouped_protocol.py auc_tests, lead claim | 'best adapted' and 'best unadapted' model named by AUC on the target labels | no: names the two models to compare | kept (requested test); second row re-chooses both models inside every resample |
| 8 | make_all.py p1_calibration | prevalence-only Brier baseline pi(1-pi) and BSS use the target's positive rate | no: reference value | kept; baseline with the UCI training prevalence is listed next to it |
| 9 | scripts/dann_final.py experiments 2-4 | DANN variants (lambda = 2, flipped labels, no batch norm) were added after the Sakar metrics of the first DANN run had been seen | indirect: choice of settings to report | not used for the primary DANN, whose lambda and learning rate are chosen on held-out UCI patients |
| 10 | scripts/dann_final.py 320-346 | 'flipped labels' variant: Sakar labels inverted for scoring only; training never receives them | no | original script left unchanged; not used by the primary protocol |
| 11 | make_all.py, grouped_protocol.py, robustness.py, all metrics | accuracy, F1, AUC, Brier, ECE, bootstrap intervals and tests on Sakar and Oxford; also the AUC of every grid setting, from which no setting is chosen | no: evaluation | kept |
| 12 | external_transfer.py | Sakar labels train the models scored on Oxford, and Oxford labels those scored on Sakar; the labels of the corpus being scored are used for scoring only | no | kept; the only step that trains on an external corpus |


No target labels used in:

- Hyper-parameter search (LogReg, SVM, RF, XGBoost, stacking meta-learner, DANN lambda and learning rate): UCI labels only.
- CORAL, CC-CORAL: target features enter through their covariance; CC-CORAL classes are UCI labels.
- DANN: target rows carry a domain label only; their task loss is masked; fixed number of epochs, last-epoch weights, no early stopping.
- Feature scaling and isotonic calibration: fitted on UCI training rows only.
- The adaptation methods read the unlabelled features of the same target recordings that are scored afterwards (transductive setting).

# Row-level tuning and leakage experiments

P0 and P1 below use row-level tuning (the July-2 draft's procedure) unless stated otherwise. P2 uses fixed settings.

## P0.1 Diff vs July-2 draft (research_paper_28_8.pdf)

| source | values_available | match | mismatch |
|---|---|---|---|
| cached_fixed_2026-05-29 | 86 | 40 | 46 |
| cached_master_2026-05-28 | 37 | 17 | 20 |
| rerun_orig_fixed | 86 | 40 | 46 |
| rerun_orig_master | 37 | 17 | 20 |
| make_all (row-level tuning, no score inversion) | 92 | 39 | 53 |


The draft inverted CORAL scores with the Sakar labels; make_all reports them raw, so the draft's CORAL rows no longer match (AUC = 1 - inverted AUC).

Match rule: value rounded to the draft's printed decimals equals the draft; 'p<0.001' rows: value < 0.001.

### Mismatches (make_all vs draft): 53 mismatched, 1 not compared (no value, or non-numeric draft text), of 93 draft values

| key | location | row | column | draft | make_all | cached_fixed_2026-05-29 | cached_master_2026-05-28 | rerun_orig_fixed | rerun_orig_master | note |
|---|---|---|---|---|---|---|---|---|---|---|
| T3.logreg.acc | Table III | Logistic Regression | Accuracy | 0.873 | 0.6170 | 0.6170 |  | 0.6170 |  |  |
| T3.logreg.f1 | Table III | Logistic Regression | F1 | 0.861 | 0.4755 | 0.4755 |  | 0.4755 |  |  |
| T3.logreg.auc | Table III | Logistic Regression | ROC-AUC | 0.851 | 0.6398 | 0.6398 |  | 0.6398 |  |  |
| T3.svm.acc | Table III | SVM (RBF) | Accuracy | 0.891 | 0.8272 | 0.8272 |  | 0.8272 |  |  |
| T3.svm.f1 | Table III | SVM (RBF) | F1 | 0.879 | 0.8000 | 0.8000 |  | 0.8000 |  |  |
| T3.svm.auc | Table III | SVM (RBF) | ROC-AUC | 0.893 | 0.8958 | 0.8958 |  | 0.8958 |  |  |
| T3.rf.acc | Table III | Random Forest | Accuracy | 0.912 | 0.8740 | 0.8740 |  | 0.8740 |  |  |
| T3.rf.f1 | Table III | Random Forest | F1 | 0.899 | 0.8569 | 0.8569 |  | 0.8569 |  |  |
| T3.rf.auc | Table III | Random Forest | ROC-AUC | 0.951 | 0.9493 | 0.9493 |  | 0.9493 |  |  |
| T3.xgb.acc | Table III | XGBoost | Accuracy | 0.921 | 0.9064 | 0.9064 |  | 0.9064 |  |  |
| T3.xgb.f1 | Table III | XGBoost | F1 | 0.905 | 0.8944 | 0.8944 |  | 0.8944 |  |  |
| T3.stack.acc | Table III | Stacking | Accuracy | 0.918 | 0.9064 | 0.9064 |  | 0.9064 |  |  |
| T3.stack.f1 | Table III | Stacking | F1 | 0.903 | 0.8936 | 0.8936 |  | 0.8936 |  |  |
| T3.stack.auc | Table III | Stacking | ROC-AUC | 0.961 | 0.9699 | 0.9699 |  | 0.9699 |  |  |
| T4.logreg.random_auc | Table IV | Logistic Regression | Random-Split AUC | 0.851 | 0.6398 | 0.6398 |  | 0.6398 |  |  |
| T4.logreg.gkf_auc | Table IV | Logistic Regression | GroupKFold AUC | 0.471 | 0.3768 | 0.3768 |  | 0.3768 |  |  |
| T4.svm.random_auc | Table IV | SVM (RBF) | Random-Split AUC | 0.893 | 0.8958 | 0.8958 |  | 0.8958 |  |  |
| T4.svm.gkf_auc | Table IV | SVM (RBF) | GroupKFold AUC | 0.481 | 0.4013 | 0.4013 |  | 0.4013 |  |  |
| T4.rf.random_auc | Table IV | Random Forest | Random-Split AUC | 0.951 | 0.9493 | 0.9493 |  | 0.9493 |  |  |
| T4.rf.gkf_auc | Table IV | Random Forest | GroupKFold AUC | 0.472 | 0.4286 | 0.4286 |  | 0.4286 |  |  |
| T5.svm.ext1_auc | Table V | SVM (RBF) | Ext1 AUC (Sakar) | 0.547 | 0.5459 | 0.5459 | 0.5459 | 0.5459 | 0.5459 | PDF Table V body is '...'; value from paper_v28_clean.tex |
| T5.stack.ext1_auc | Table V | Stacking | Ext1 AUC (Sakar) | 0.582 | 0.5794 | 0.5794 | 0.5820 | 0.5794 | 0.5820 | PDF Table V body is '...'; value from paper_v28_clean.tex |
| T5.stack.ext2_auc | Table V | Stacking | Ext2 AUC (Oxford) | 0.667 | 0.6529 | 0.6529 | 0.6670 | 0.6529 | 0.6671 | PDF Table V body is '...'; value from paper_v28_clean.tex |
| T7.svm.acc | Table VII | Baseline SVM | Acc. | 0.643 | 0.6098 | 0.6098 | 0.6098 | 0.6098 | 0.6098 |  |
| T7.svm.auc | Table VII | Baseline SVM | AUC | 0.547 | 0.5459 | 0.5459 | 0.5459 | 0.5459 | 0.5459 |  |
| T7.svm.sens | Table VII | Baseline SVM | Sens. | 0.680 | 0.6791 | 0.6791 | 0.6791 | 0.6791 | 0.6791 |  |
| T7.svm.spec | Table VII | Baseline SVM | Spec. | 0.410 | 0.4062 | 0.4062 | 0.4062 | 0.4062 | 0.4062 |  |
| T7.svm.bal | Table VII | Baseline SVM | Bal. | 0.545 | 0.5427 | 0.5427 | 0.5427 | 0.5427 | 0.5427 |  |
| T7.coral.acc | Table VII | CORAL | Acc. | 0.521 | 0.5476 | 0.4563 | 0.6905 | 0.4563 | 0.6905 |  |
| T7.coral.f1 | Table VII | CORAL | F1 | 0.312 | 0.6774 | 0.5113 | 0.8166 | 0.5113 | 0.8166 |  |
| T7.coral.auc | Table VII | CORAL | AUC | 0.519 | 0.4813 | 0.5187 | 0.4319 | 0.5187 | 0.4319 |  |
| T7.coral.sens | Table VII | CORAL | Sens. | 0.487 | 0.6365 | 0.3812 | 0.9238 | 0.3812 | 0.9238 |  |
| T7.coral.spec | Table VII | CORAL | Spec. | 0.556 | 0.2865 | 0.6771 | 0.0052 | 0.6771 | 0.0052 |  |
| T7.coral.bal | Table VII | CORAL | Bal. | 0.521 | 0.4615 | 0.5291 | 0.4645 | 0.5291 | 0.4645 |  |
| T7.dann_mean.acc | Table VII | DANN (mean) | Acc. | 0.587 | 0.4916 | 0.4916 | 0.5004 | 0.4916 | 0.5004 |  |
| T7.dann_mean.auc | Table VII | DANN (mean) | AUC | 0.593 | 0.6875 | 0.6875 | 0.5860 | 0.6875 | 0.5860 |  |
| T7.cc_minus_coral_auc | Table VII / Abstract / Sec VI-E | CC-CORAL minus CORAL | AUC gain | +0.158 | 0.1956 | 0.1582 |  | 0.1582 |  |  |
| T8.mcnemar.svm_coral.p | Table VIII | McNemar: SVM vs. CORAL | p | p<0.001 | 0.0091 | 3.640e-08 |  | 3.640e-08 |  |  |
| T8.mcnemar.coral_dann.p | Table VIII | McNemar: CORAL vs. DANN | p | p=0.113 | 0.0672 | 0.1126 |  | 0.1126 |  |  |
| T8.boot_svm_auc.lo | Table VIII | Bootstrap SVM AUC CI (Sakar) | lower | 0.499 | 0.4985 | 0.4985 |  | 0.4985 |  |  |
| X.threshold.tstar | Sec VI-D / Fig 1 | SVM on Sakar | F1-optimal t* | 0.31 | 0.1000 | 0.1000 |  | 0.1000 |  |  |
| X.threshold.f1_at_tstar | Sec VI-D | SVM on Sakar | F1 at t* | 0.804 | 0.8451 | 0.8451 |  | 0.8451 |  |  |
| X.dann.f1_seed42 | Sec VI-E / VII-D | DANN lambda=1 seed 42 | F1 (Sakar) | 0.554 | 0.5302 | 0.5302 | 0.5538 | 0.5302 | 0.5538 |  |
| X.dann.f1_seed123 | Sec VI-E / VII-D | DANN lambda=1 seed 123 | F1 (Sakar) | 0.553 | 0.4837 | 0.4837 | 0.5530 | 0.4837 | 0.5530 |  |
| X.dann.f1_seed456 | Sec VI-E / VII-D | DANN lambda=1 seed 456 | F1 (Sakar) | 0.575 | 0.5222 | 0.5222 | 0.5751 | 0.5222 | 0.5751 |  |
| X.dann_lambda2.f1_mean | Sec VII-D | DANN lambda=2 | F1 (Sakar) mean | near 0.50 | 0.5172 | 0.5172 |  | 0.5172 |  | 'stayed near 0.50' |
| F1.random_auc.lo | Fig 1 | Random-Split Eval | AUC range low | 0.85 | 0.6398 | 0.6398 |  | 0.6398 |  | min of Table III AUC |
| F1.gkf_auc.lo | Fig 1 / Abstract | GroupKFold Eval | AUC range low | 0.47 | 0.3768 | 0.3768 |  | 0.3768 |  | min of Table IV GKF AUC |
| F3.svm.uci_auc | Fig 3 | SVM | Random UCI AUC | 0.893 | 0.8958 | 0.8958 |  | 0.8958 |  |  |
| F3.svm.gkf_auc | Fig 3 | SVM | GroupKFold AUC | 0.481 | 0.4013 | 0.4013 |  | 0.4013 |  |  |
| F3.svm.sakar_auc | Fig 3 | SVM | Cross-corpus Sakar AUC | 0.547 | 0.5459 | 0.5459 | 0.5459 | 0.5459 | 0.5459 |  |
| F4.jitter_mean.uci | Fig 4 / Sec VII-F | Jitter(%) | UCI mean | 0.00613 | 0.0062 |  |  |  |  |  |
| F4.hnr_mean.uci | Fig 4 / Sec VII-F | HNR | UCI mean | 21.67 | 21.6795 |  |  |  |  |  |
| X.leak_xgb_auc | Sec XI Conclusion | XGBoost with UPDRS | ROC-AUC | 0.995 | 1.0000 |  | 1.0000 |  | 1.0000 | source traced in p0_xgb_with_updrs.csv |


### Matches (make_all vs draft): 39

| key | draft | make_all |
|---|---|---|
| T3.xgb.auc | 0.972 | 0.9719 |
| T4.xgb.random_auc | 0.972 | 0.9719 |
| T4.xgb.gkf_auc | 0.478 | 0.4776 |
| T4.xgb.drop | 0.494 | 0.4943 |
| T5.logreg.ext1_auc | 0.724 | 0.7242 |
| T5.logreg.ext2_auc | 0.673 | 0.6735 |
| T5.svm.ext2_auc | 0.722 | 0.7222 |
| T5.rf.ext1_auc | 0.572 | 0.5719 |
| T5.rf.ext2_auc | 0.647 | 0.6474 |
| T5.xgb.ext1_auc | 0.582 | 0.5824 |
| T5.xgb.ext2_auc | 0.599 | 0.5988 |
| T6.uci.brier | 0.0647 | 0.0647 |
| T6.uci.ece | 0.0346 | 0.0346 |
| T6.ext1.brier | 0.2008 | 0.2008 |
| T6.ext1.ece | 0.1684 | 0.1684 |
| T6.degradation | 3.11 | 3.1057 |
| T7.svm.f1 | 0.722 | 0.7220 |
| T7.cc_coral.acc | 0.418 | 0.4180 |
| T7.cc_coral.f1 | 0.404 | 0.4038 |
| T7.cc_coral.auc | 0.677 | 0.6769 |
| T7.cc_coral.sens | 0.264 | 0.2642 |
| T7.cc_coral.spec | 0.870 | 0.8698 |
| T7.cc_coral.bal | 0.567 | 0.5670 |
| T7.dann_mean.f1 | 0.512 | 0.5120 |
| T7.dann_mean.sens | 0.358 | 0.3582 |
| T7.dann_mean.spec | 0.884 | 0.8837 |
| T7.dann_mean.bal | 0.621 | 0.6209 |
| T8.mcnemar.svm_logreg.p | p=0.005 | 0.0051 |
| T8.mcnemar.svm_cc_coral.p | p<0.001 | 9.482e-13 |
| T8.boot_svm_auc.hi | 0.591 | 0.5912 |
| T8.wilcoxon.p | p=0.125 | 0.1250 |
| X.threshold.f1_at_05 | 0.722 | 0.7220 |
| F1.random_auc.hi | 0.97 | 0.9719 |
| F1.gkf_auc.hi | 0.48 | 0.4776 |
| F1.cross_auc.lo | 0.55 | 0.5459 |
| F1.cross_auc.hi | 0.72 | 0.7242 |
| F4.jitter_mean.sakar | 0.00232 | 0.0023 |
| F4.hnr_mean.sakar | 18.86 | 18.8596 |
| F4.ks_n_sig | 13 | 13.0000 |


## P0.2 XGBoost with UPDRS (source of '0.995')

Source: `results/p0_xgb_with_updrs.csv`

| run | features | n_test | accuracy | f1 | roc_auc | params |
|---|---|---|---|---|---|---|
| make_all draft protocol, random 80/20 split | f18 + motor_UPDRS + total_UPDRS (20) | 1175.0000 | 1.0000 | 1.0000 | 1.0000 | {'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} |
| reproduction of March-2026 setting: 9 held-out subjects [5, 9, 14, 20, 26, 27, 30, 31, 40] | all columns except subject# (21), incl. test_time, motor_UPDRS, total_UPDRS | 1235.0000 | 0.9951 | 0.9933 | 0.9999 | {'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8} |
| file model_comparison.csv (2026-03-04, outside repo: ../results/tables/) | per v22-v26 drafts: '22 features' |  | 0.9951 | 0.9933 | 0.9999 | parkinsons_ml_project config.yaml |


## P0.3 Table III (row-level tuning)

Source: `results/tables/table3_internal_uci18.csv`

| Learner | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.6170 | 0.4755 | 0.6398 |
| SVM (RBF) | 0.8272 | 0.8000 | 0.8958 |
| Random Forest | 0.8740 | 0.8569 | 0.9493 |
| XGBoost | 0.9064 | 0.8944 | 0.9719 |
| Stacking | 0.9064 | 0.8936 | 0.9699 |
| XGBoost + motor/total_UPDRS (leakage) | 1.0000 | 1.0000 | 1.0000 |


## Table IV (row-level tuning)

Source: `results/tables/table4_groupkfold.csv`

| Learner | Random-Split AUC | GroupKFold AUC | GroupKFold AUC SD | GroupKFold pooled-OOF AUC |
|---|---|---|---|---|
| Logistic Regression | 0.6398 | 0.3768 | 0.0485 | 0.3653 |
| SVM (RBF) | 0.8958 | 0.4013 | 0.0456 | 0.4408 |
| Random Forest | 0.9493 | 0.4286 | 0.1656 | 0.3983 |
| XGBoost | 0.9719 | 0.4776 | 0.1678 | 0.4416 |


## Table IV per fold

Source: `results/p0_groupkfold_folds.csv`

| fold | model | n_test_subjects | n_test | test_prevalence | auc_random_split_tuning | auc_nested |
|---|---|---|---|---|---|---|
| 0 | logreg | 8 | 1137 | 0.7071 | 0.4004 | 0.4418 |
| 0 | svm | 8 | 1137 | 0.7071 | 0.4171 | 0.4171 |
| 0 | rf | 8 | 1137 | 0.7071 | 0.4255 | 0.4404 |
| 0 | xgb | 8 | 1137 | 0.7071 | 0.4927 | 0.4684 |
| 1 | logreg | 9 | 1233 | 0.3528 | 0.2835 | 0.2835 |
| 1 | svm | 9 | 1233 | 0.3528 | 0.4742 | 0.3921 |
| 1 | rf | 9 | 1233 | 0.3528 | 0.4252 | 0.4243 |
| 1 | xgb | 9 | 1233 | 0.3528 | 0.3735 | 0.3063 |
| 2 | logreg | 8 | 1139 | 0.3222 | 0.3922 | 0.4310 |
| 2 | svm | 8 | 1139 | 0.3222 | 0.3934 | 0.4139 |
| 2 | rf | 8 | 1139 | 0.3222 | 0.5987 | 0.5077 |
| 2 | xgb | 8 | 1139 | 0.3222 | 0.6972 | 0.4712 |
| 3 | logreg | 8 | 1139 | 0.5584 | 0.3846 | 0.5311 |
| 3 | svm | 8 | 1139 | 0.5584 | 0.3333 | 0.4035 |
| 3 | rf | 8 | 1139 | 0.5584 | 0.5643 | 0.5450 |
| 3 | xgb | 8 | 1139 | 0.5584 | 0.6033 | 0.5804 |
| 4 | logreg | 9 | 1227 | 0.2380 | 0.4235 | 0.4379 |
| 4 | svm | 9 | 1227 | 0.2380 | 0.3883 | 0.2465 |
| 4 | rf | 9 | 1227 | 0.2380 | 0.1291 | 0.1304 |
| 4 | xgb | 9 | 1227 | 0.2380 | 0.2212 | 0.2426 |


## Table V (row-level tuning)

Source: `results/tables/table5_cross_corpus.csv`

| Learner | Ext1 AUC (Sakar) | Ext2 AUC (Oxford) |
|---|---|---|
| Logistic Regression | 0.7242 | 0.6735 |
| SVM (RBF) | 0.5459 | 0.7222 |
| Random Forest | 0.5719 | 0.6474 |
| XGBoost | 0.5824 | 0.5988 |
| Stacking | 0.5794 | 0.6529 |


## Table VI (draft rule)

Source: `results/tables/table6_calibration_draft_rule.csv`

| Setting | Brier (best) | ECE |
|---|---|---|
| UCI internal (XGBoost, 18 feat.) | 0.0647 | 0.0346 |
| Ext1 transfer (Logistic Regression, 13 feat.) | 0.2008 | 0.1684 |
| Degradation factor | 3.1057 |  |


## Table VII (row-level tuning, uncentred, raw scores)

Source: `results/tables/table7_adaptation_sakar.csv`

| Method | Acc. | F1 | AUC | Sens. | Spec. | Bal. |
|---|---|---|---|---|---|---|
| Baseline SVM | 0.6098 | 0.7220 | 0.5459 | 0.6791 | 0.4062 | 0.5427 |
| CORAL | 0.5476 | 0.6774 | 0.4813 | 0.6365 | 0.2865 | 0.4615 |
| CC-CORAL | 0.4180 | 0.4038 | 0.6769 | 0.2642 | 0.8698 | 0.5670 |
| DANN (mean) | 0.4916 | 0.5120 | 0.6875 | 0.3582 | 0.8837 | 0.6209 |


## Table VIII as in draft (superseded)

Source: `results/tables/table8_stats_draft_superseded.csv`

| Test | Statistic | p | Detail |
|---|---|---|---|
| McNemar: SVM vs. LogReg | 7.8377 | 0.0051 | b=146, c=199 |
| McNemar: SVM vs. CORAL | 6.8039 | 0.0091 | b=179, c=132 |
| McNemar: SVM vs. CC-CORAL | 50.9484 | 9.482e-13 | b=276, c=131 |
| McNemar: CORAL vs. DANN | 3.3503 | 0.0672 | b=235, c=196 |
| Bootstrap SVM AUC CI (Sakar, rows) | 0.5465 |  | [0.498, 0.591] |
| Wilcoxon UCI-13 vs. Ext1 AUC (5 models) | 1.0000 | 0.1250 | n=5 |


## DANN runs (lambda=1 and lambda=2)

Source: `results/tables/dann_runs.csv`

| config | target | seed | f1 | sens | spec | auc | acc |
|---|---|---|---|---|---|---|---|
| lambda=2 (dann_final.py experiment 2) | Sakar | 42 | 0.5607 | 0.4220 | 0.7552 | 0.6614 | 0.5066 |
| lambda=2 (dann_final.py experiment 2) | Sakar | 123 | 0.4291 | 0.2819 | 0.9062 | 0.6160 | 0.4405 |
| lambda=2 (dann_final.py experiment 2) | Sakar | 456 | 0.5617 | 0.4113 | 0.8438 | 0.6680 | 0.5212 |
| lambda=2 (dann_final.py experiment 2) | Oxford | 42 | 0.4171 | 0.2653 | 0.9792 | 0.6499 | 0.4410 |
| lambda=2 (dann_final.py experiment 2) | Oxford | 123 | 0.4108 | 0.2585 | 1.0000 | 0.6709 | 0.4410 |
| lambda=2 (dann_final.py experiment 2) | Oxford | 456 | 0.4127 | 0.2653 | 0.9375 | 0.6190 | 0.4308 |
| lambda=1 (fixed_pipeline.py) | Sakar | 42 | 0.5302 | 0.3812 | 0.8333 | 0.6853 | 0.4960 |
| lambda=1 (fixed_pipeline.py) | Sakar | 123 | 0.4837 | 0.3280 | 0.9167 | 0.6656 | 0.4775 |
| lambda=1 (fixed_pipeline.py) | Sakar | 456 | 0.5222 | 0.3652 | 0.9010 | 0.7117 | 0.5013 |


## Fig 4 KS tests UCI vs Sakar

Source: `results/tables/fig4_ks_uci_vs_sakar.csv`

| feature | ks_stat | ks_p | mean_uci | mean_sakar |
|---|---|---|---|---|
| Jitter(%) | 0.68142 | 7.532e-304 | 0.00615 | 0.00232 |
| Jitter(Abs) | 0.59287 | 1.482e-222 | 4.403e-05 | 1.673e-05 |
| Jitter:RAP | 0.81517 | 1.067e-321 | 0.00299 | 6.050e-04 |
| Jitter:PPQ5 | 0.68527 | 8.307e-308 | 0.00328 | 0.00116 |
| Jitter:DDP | 0.81517 | 1.067e-321 | 0.00896 | 0.00182 |
| Shimmer | 0.45676 | 1.474e-127 | 0.03404 | 0.06747 |
| Shimmer(dB) | 0.43620 | 7.162e-116 | 0.31096 | 0.60642 |
| Shimmer:APQ3 | 0.42919 | 4.906e-112 | 0.01716 | 0.03438 |
| Shimmer:APQ5 | 0.45880 | 9.449e-129 | 0.02014 | 0.04117 |
| Shimmer:APQ11 | 0.47901 | 6.120e-141 | 0.02748 | 0.05537 |
| Shimmer:DDA | 0.42919 | 4.906e-112 | 0.05147 | 0.10313 |
| NHR | 0.13649 | 2.413e-11 | 0.03212 | 0.05113 |
| HNR | 0.26667 | 1.769e-42 | 21.67950 | 18.85963 |


## Selected hyper-parameters

Source: `results/p0_selected_hyperparams.csv`

| protocol | feature_set | model | params | inner_cv_auc | outer_fold | outer_fold_auc |
|---|---|---|---|---|---|---|
| draft (StratifiedKFold inner CV) | f18 | logreg | {'clf__C': 100} | 0.6575 |  |  |
| draft (StratifiedKFold inner CV) | f18 | svm | {'clf__C': 100, 'clf__gamma': 'auto'} | 0.9017 |  |  |
| draft (StratifiedKFold inner CV) | f18 | rf | {'max_depth': None, 'min_samples_split': 2, 'n_estimators': 500} | 0.9549 |  |  |
| draft (StratifiedKFold inner CV) | f18 | xgb | {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 200, 'subsample': 0.8} | 0.9786 |  |  |
| draft (StratifiedKFold inner CV) | f18 | stack | RF+XGB+SVM (tuned above), LogisticRegression meta |  |  |  |
| draft (StratifiedKFold inner CV) | f13 | logreg | {'clf__C': 1} | 0.6156 |  |  |
| draft (StratifiedKFold inner CV) | f13 | svm | {'clf__C': 100, 'clf__gamma': 'scale'} | 0.7238 |  |  |
| draft (StratifiedKFold inner CV) | f13 | rf | {'max_depth': None, 'min_samples_split': 5, 'n_estimators': 500} | 0.7411 |  |  |
| draft (StratifiedKFold inner CV) | f13 | xgb | {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 300, 'subsample': 0.8} | 0.7374 |  |  |
| draft (StratifiedKFold inner CV) | f13 | stack | RF+XGB+SVM (tuned above), LogisticRegression meta |  |  |  |
| group (GroupKFold subject# inner CV) | f18 | logreg | {'clf__C': 0.001} | 0.4774 |  |  |
| group (GroupKFold subject# inner CV) | f18 | svm | {'clf__C': 0.1, 'clf__gamma': 0.001} | 0.4499 |  |  |
| group (GroupKFold subject# inner CV) | f18 | rf | {'max_depth': 20, 'min_samples_split': 5, 'n_estimators': 100} | 0.2997 |  |  |
| group (GroupKFold subject# inner CV) | f18 | xgb | {'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 300, 'subsample': 0.8} | 0.3273 |  |  |
| group (GroupKFold subject# inner CV) | f18 | stack | RF+XGB+SVM (tuned above), LogisticRegression meta; group-disjoint meta folds; meta coefficients rf=-1.28, xgb=-0.98, svm=-1.64 |  |  |  |
| group (GroupKFold subject# inner CV) | f13 | logreg | {'clf__C': 0.001} | 0.4844 |  |  |
| group (GroupKFold subject# inner CV) | f13 | svm | {'clf__C': 0.1, 'clf__gamma': 0.001} | 0.4766 |  |  |
| group (GroupKFold subject# inner CV) | f13 | rf | {'max_depth': 20, 'min_samples_split': 5, 'n_estimators': 100} | 0.4712 |  |  |
| group (GroupKFold subject# inner CV) | f13 | xgb | {'learning_rate': 0.3, 'max_depth': 7, 'n_estimators': 300, 'subsample': 0.8} | 0.4692 |  |  |
| group (GroupKFold subject# inner CV) | f13 | stack | RF+XGB+SVM (tuned above), LogisticRegression meta; group-disjoint meta folds; meta coefficients rf=-0.56, xgb=-0.13, svm=-2.14 |  |  |  |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | logreg | {'clf__C': 0.001} | 0.4645 | 0.0000 | 0.4418 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | logreg | {'clf__C': 100} | 0.5543 | 1.0000 | 0.2835 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | logreg | {'clf__C': 0.001} | 0.5758 | 2.0000 | 0.4310 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | logreg | {'clf__C': 0.001} | 0.6154 | 3.0000 | 0.5311 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | logreg | {'clf__C': 0.001} | 0.5216 | 4.0000 | 0.4379 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | svm | {'clf__C': 100, 'clf__gamma': 'scale'} | 0.5366 | 0.0000 | 0.4171 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | svm | {'clf__C': 0.1, 'clf__gamma': 0.001} | 0.5206 | 1.0000 | 0.3921 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | svm | {'clf__C': 1, 'clf__gamma': 0.001} | 0.5687 | 2.0000 | 0.4139 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | svm | {'clf__C': 1, 'clf__gamma': 0.001} | 0.5753 | 3.0000 | 0.4035 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | svm | {'clf__C': 0.1, 'clf__gamma': 'scale'} | 0.5781 | 4.0000 | 0.2465 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | rf | {'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 100} | 0.4223 | 0.0000 | 0.4404 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | rf | {'max_depth': None, 'min_samples_split': 2, 'n_estimators': 100} | 0.4212 | 1.0000 | 0.4243 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | rf | {'max_depth': 10, 'min_samples_split': 10, 'n_estimators': 100} | 0.3792 | 2.0000 | 0.5077 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | rf | {'max_depth': 10, 'min_samples_split': 10, 'n_estimators': 100} | 0.3757 | 3.0000 | 0.5450 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | rf | {'max_depth': None, 'min_samples_split': 10, 'n_estimators': 100} | 0.5026 | 4.0000 | 0.1304 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | xgb | {'learning_rate': 0.3, 'max_depth': 5, 'n_estimators': 300, 'subsample': 0.8} | 0.4083 | 0.0000 | 0.4684 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | xgb | {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} | 0.5398 | 1.0000 | 0.3063 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | xgb | {'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} | 0.3444 | 2.0000 | 0.4712 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | xgb | {'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8} | 0.4018 | 3.0000 | 0.5804 |
| nested GroupKFold (outer 5 x inner GroupKFold 5) | f18 | xgb | {'learning_rate': 0.3, 'max_depth': 3, 'n_estimators': 200, 'subsample': 0.8} | 0.5222 | 4.0000 | 0.2426 |


## P1.4 DeLong + subject-clustered bootstrap (Sakar)

Source: `results/p1_auc_tests.csv`

| corpus | kind | model_a | model_b | auc_a | auc_b | delta_auc | delong_se | delong_z | delong_p | delong_ci_lo | delong_ci_hi | cboot_ci_lo | cboot_ci_hi | cboot_p | n_boot_valid | n_subjects | n_recordings | n_boot_skipped | dann_seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sakar (Ext1) | pair | svm | logreg | 0.5459 | 0.7242 | -0.1783 | 0.0307 | -5.7986 | 6.689e-09 | -0.2386 | -0.1180 | -0.2598 | -0.0984 | 0.0020 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | svm | coral | 0.5459 | 0.4813 | 0.0646 | 0.0338 | 1.9121 | 0.0559 | -0.0016 | 0.1308 | -0.0199 | 0.1502 | 0.1339 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | svm | cc_coral | 0.5459 | 0.6769 | -0.1311 | 0.0227 | -5.7632 | 8.254e-09 | -0.1756 | -0.0865 | -0.1856 | -0.0736 | 0.0020 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | coral | dann | 0.4813 | 0.6853 | -0.2040 | 0.0307 | -6.6375 | 3.191e-11 | -0.2642 | -0.1437 | -0.2830 | -0.1212 | 0.0020 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | cc_coral | coral | 0.6769 | 0.4813 | 0.1956 | 0.0331 | 5.9114 | 3.391e-09 | 0.1308 | 0.2605 | 0.1035 | 0.2849 | 0.0020 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | cc_coral | dann | 0.6769 | 0.6853 | -0.0083 | 0.0221 | -0.3760 | 0.7069 | -0.0517 | 0.0351 | -0.0583 | 0.0421 | 0.7912 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | logreg | cc_coral | 0.7242 | 0.6769 | 0.0472 | 0.0227 | 2.0836 | 0.0372 | 0.0028 | 0.0917 | -0.0145 | 0.1090 | 0.1059 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | logreg | dann | 0.7242 | 0.6853 | 0.0389 | 0.0218 | 1.7825 | 0.0747 | -0.0039 | 0.0817 | -0.0144 | 0.0897 | 0.1578 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | pair | svm | dann | 0.5459 | 0.6853 | -0.1394 | 0.0276 | -5.0435 | 4.572e-07 | -0.1936 | -0.0852 | -0.2005 | -0.0713 | 0.0020 | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | svm |  | 0.5459 |  |  |  |  |  |  |  | 0.4899 | 0.5979 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | logreg |  | 0.7242 |  |  |  |  |  |  |  | 0.6544 | 0.7907 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | rf |  | 0.5719 |  |  |  |  |  |  |  | 0.5116 | 0.6301 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | xgb |  | 0.5824 |  |  |  |  |  |  |  | 0.5246 | 0.6409 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | stack |  | 0.5794 |  |  |  |  |  |  |  | 0.5218 | 0.6356 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | coral |  | 0.4813 |  |  |  |  |  |  |  | 0.4200 | 0.5424 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | cc_coral |  | 0.6769 |  |  |  |  |  |  |  | 0.6124 | 0.7405 |  | 1000 | 252 | 756 | 0 | 42 |
| Sakar (Ext1) | model | dann |  | 0.6853 |  |  |  |  |  |  |  | 0.6268 | 0.7380 |  | 1000 | 252 | 756 | 0 | 42 |


Wilcoxon UCI vs Sakar (P1.5): removed; not computed for the corrected Table VIII.

## P1.4 Corrected Table VIII

Source: `results/tables/table8_auc_tests.csv`

| Comparison | Delta AUC | DeLong p | Cluster-boot 95% CI | Cluster-boot p |
|---|---|---|---|---|
| SVM vs. LogReg | -0.1783 | 6.689e-09 | [-0.260, -0.098] | 0.0020 |
| SVM vs. CORAL | 0.0646 | 0.0559 | [-0.020, 0.150] | 0.1339 |
| SVM vs. CC-CORAL | -0.1311 | 8.254e-09 | [-0.186, -0.074] | 0.0020 |
| CORAL vs. DANN | -0.2040 | 3.191e-11 | [-0.283, -0.121] | 0.0020 |
| CC-CORAL vs. CORAL | 0.1956 | 3.391e-09 | [0.103, 0.285] | 0.0020 |
| CC-CORAL vs. DANN | -0.0083 | 0.7069 | [-0.058, 0.042] | 0.7912 |
| LogReg vs. CC-CORAL | 0.0472 | 0.0372 | [-0.015, 0.109] | 0.1059 |
| LogReg vs. DANN | 0.0389 | 0.0747 | [-0.014, 0.090] | 0.1578 |
| SVM vs. DANN | -0.1394 | 4.572e-07 | [-0.200, -0.071] | 0.0020 |
| SVM AUC (Sakar) | 0.5459 |  | [0.490, 0.598] |  |


## P1.4 CORAL covariance: as coded vs mean-centred

Source: `results/p1_coral_centering.csv`

| corpus | covariance | model_a | model_b | auc_a | auc_b | delta_auc | delong_p | cboot_ci_lo | cboot_ci_hi | cboot_p |
|---|---|---|---|---|---|---|---|---|---|---|
| Sakar (Ext1) | as_coded | cc_coral | coral | 0.6769 | 0.4813 | 0.1956 | 3.391e-09 | 0.1035 | 0.2849 | 0.0020 |
| Sakar (Ext1) | as_coded | cc_coral | svm | 0.6769 | 0.5459 | 0.1311 | 8.254e-09 | 0.0736 | 0.1856 | 0.0020 |
| Sakar (Ext1) | as_coded | cc_coral | logreg | 0.6769 | 0.7242 | -0.0472 | 0.0372 | -0.1090 | 0.0145 | 0.1059 |
| Sakar (Ext1) | as_coded | cc_coral | dann | 0.6769 | 0.6853 | -0.0083 | 0.7069 | -0.0583 | 0.0421 | 0.7912 |
| Sakar (Ext1) | as_coded | coral | svm | 0.4813 | 0.5459 | -0.0646 | 0.0559 | -0.1502 | 0.0199 | 0.1339 |
| Sakar (Ext1) | as_coded | coral | logreg | 0.4813 | 0.7242 | -0.2429 | 5.477e-12 | -0.3477 | -0.1431 | 0.0020 |
| Sakar (Ext1) | as_coded | coral | dann | 0.4813 | 0.6853 | -0.2040 | 3.191e-11 | -0.2830 | -0.1212 | 0.0020 |
| Sakar (Ext1) | mean_centred | cc_coral | coral | 0.6216 | 0.4320 | 0.1897 | 2.693e-07 | 0.0837 | 0.2975 | 0.0020 |
| Sakar (Ext1) | mean_centred | cc_coral | svm | 0.6216 | 0.5459 | 0.0758 | 0.0018 | 0.0069 | 0.1327 | 0.0260 |
| Sakar (Ext1) | mean_centred | cc_coral | logreg | 0.6216 | 0.7242 | -0.1025 | 3.036e-05 | -0.1690 | -0.0422 | 0.0060 |
| Sakar (Ext1) | mean_centred | cc_coral | dann | 0.6216 | 0.6853 | -0.0636 | 0.0155 | -0.1227 | -0.0034 | 0.0380 |
| Sakar (Ext1) | mean_centred | coral | svm | 0.4320 | 0.5459 | -0.1139 | 3.161e-05 | -0.1844 | -0.0447 | 0.0020 |
| Sakar (Ext1) | mean_centred | coral | logreg | 0.4320 | 0.7242 | -0.2922 | 7.823e-16 | -0.4045 | -0.1823 | 0.0020 |
| Sakar (Ext1) | mean_centred | coral | dann | 0.4320 | 0.6853 | -0.2533 | 1.891e-15 | -0.3404 | -0.1638 | 0.0020 |


## P1.4 CORAL covariance: metrics per model

Source: `results/p1_coral_centering_metrics.csv`

| corpus | covariance | model | acc | f1 | auc | sens | spec | bal | auc_cboot_ci_lo | auc_cboot_ci_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| Sakar (Ext1) | as_coded | coral | 0.5476 | 0.6774 | 0.4813 | 0.6365 | 0.2865 | 0.4615 | 0.4200 | 0.5424 |
| Sakar (Ext1) | as_coded | cc_coral | 0.4180 | 0.4038 | 0.6769 | 0.2642 | 0.8698 | 0.5670 | 0.6124 | 0.7405 |
| Sakar (Ext1) | not_used | svm | 0.6098 | 0.7220 | 0.5459 | 0.6791 | 0.4062 | 0.5427 | 0.4899 | 0.5979 |
| Sakar (Ext1) | not_used | logreg | 0.6799 | 0.7627 | 0.7242 | 0.6897 | 0.6510 | 0.6704 | 0.6544 | 0.7907 |
| Sakar (Ext1) | not_used | dann | 0.4960 | 0.5302 | 0.6853 | 0.3812 | 0.8333 | 0.6073 | 0.6268 | 0.7380 |
| Sakar (Ext1) | mean_centred | coral | 0.6905 | 0.8166 | 0.4320 | 0.9238 | 0.0052 | 0.4645 | 0.3679 | 0.4962 |
| Sakar (Ext1) | mean_centred | cc_coral | 0.4127 | 0.3967 | 0.6216 | 0.2589 | 0.8646 | 0.5617 | 0.5549 | 0.6822 |


## P1.6 Calibration, same model per corpus

Source: `results/p1_calibration_same_model.csv`

| model | features | corpus | n | prevalence | auc | auc_isotonic | brier_raw | brier_isotonic | ece_raw_draft_bins | ece_raw | ece_isotonic | brier_prevalence_only_target | brier_prevalence_only_uci_train | bss_raw_vs_target_prevalence | bss_isotonic_vs_target_prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | f13 | UCI test | 1175 | 0.4315 | 0.6164 | 0.6162 | 0.2381 | 0.2355 | 0.0235 | 0.0235 | 0.0081 | 0.2453 | 0.2453 | 0.0294 | 0.0398 |
| logreg | f13 | Sakar | 756 | 0.7460 | 0.7242 | 0.7185 | 0.2008 | 0.2006 | 0.1684 | 0.1684 | 0.1904 | 0.1895 | 0.2885 | -0.0599 | -0.0585 |
| logreg | f13 | Oxford | 195 | 0.7538 | 0.6735 | 0.6718 | 0.3003 | 0.3047 | 0.3561 | 0.3561 | 0.3634 | 0.1856 | 0.2896 | -0.6184 | -0.6422 |
| svm | f13 | UCI test | 1175 | 0.4315 | 0.6965 | 0.6949 | 0.2158 | 0.2181 | 0.0346 | 0.0346 | 0.0487 | 0.2453 | 0.2453 | 0.1203 | 0.1109 |
| svm | f13 | Sakar | 756 | 0.7460 | 0.5459 | 0.5439 | 0.2527 | 0.2513 | 0.1924 | 0.1924 | 0.1769 | 0.1895 | 0.2885 | -0.3338 | -0.3262 |
| svm | f13 | Oxford | 195 | 0.7538 | 0.7222 | 0.7240 | 0.3073 | 0.3111 | 0.3598 | 0.3598 | 0.3682 | 0.1856 | 0.2896 | -0.6563 | -0.6763 |
| rf | f13 | UCI test | 1175 | 0.4315 | 0.7252 | 0.7240 | 0.2084 | 0.2088 | 0.0250 | 0.0250 | 0.0253 | 0.2453 | 0.2453 | 0.1505 | 0.1488 |
| rf | f13 | Sakar | 756 | 0.7460 | 0.5719 | 0.5697 | 0.2297 | 0.2242 | 0.1945 | 0.1945 | 0.1670 | 0.1895 | 0.2885 | -0.2122 | -0.1836 |
| rf | f13 | Oxford | 195 | 0.7538 | 0.6474 | 0.6506 | 0.3111 | 0.3186 | 0.3601 | 0.3601 | 0.3678 | 0.1856 | 0.2896 | -0.6764 | -0.7170 |
| xgb | f13 | UCI test | 1175 | 0.4315 | 0.7327 | 0.7307 | 0.2137 | 0.2065 | 0.0800 | 0.0800 | 0.0199 | 0.2453 | 0.2453 | 0.1288 | 0.1581 |
| xgb | f13 | Sakar | 756 | 0.7460 | 0.5824 | 0.5827 | 0.2497 | 0.2304 | 0.1884 | 0.1884 | 0.1352 | 0.1895 | 0.2885 | -0.3179 | -0.2162 |
| xgb | f13 | Oxford | 195 | 0.7538 | 0.5988 | 0.5959 | 0.3876 | 0.3353 | 0.3988 | 0.3988 | 0.3661 | 0.1856 | 0.2896 | -1.0886 | -0.8067 |
| stack | f13 | UCI test | 1175 | 0.4315 | 0.7392 | 0.7385 | 0.2044 | 0.2049 | 0.0384 | 0.0384 | 0.0336 | 0.2453 | 0.2453 | 0.1668 | 0.1645 |
| stack | f13 | Sakar | 756 | 0.7460 | 0.5794 | 0.5768 | 0.2227 | 0.2222 | 0.1169 | 0.1169 | 0.1158 | 0.1895 | 0.2885 | -0.1754 | -0.1725 |
| stack | f13 | Oxford | 195 | 0.7538 | 0.6529 | 0.6499 | 0.3204 | 0.3338 | 0.3667 | 0.3667 | 0.3771 | 0.1856 | 0.2896 | -0.7267 | -0.7990 |
| xgb | f18 | UCI test | 1175 | 0.4315 | 0.9719 |  | 0.0647 |  | 0.0346 | 0.0346 |  | 0.2453 | 0.2453 | 0.7364 |  |


## P1.6 Corrected Table VI

Source: `results/tables/table6_calibration_same_model.csv`

| Learner | Brier UCI | Brier Sakar | Sakar/UCI | Prev.-only Sakar | BSS Sakar | Brier Oxford | Prev.-only Oxford | ECE UCI | ECE Sakar |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.2381 | 0.2008 | 0.8434 | 0.1895 | -0.0599 | 0.3003 | 0.1856 | 0.0235 | 0.1684 |
| SVM (RBF) | 0.2158 | 0.2527 | 1.1710 | 0.1895 | -0.3338 | 0.3073 | 0.1856 | 0.0346 | 0.1924 |
| Random Forest | 0.2084 | 0.2297 | 1.1022 | 0.1895 | -0.2122 | 0.3111 | 0.1856 | 0.0250 | 0.1945 |
| XGBoost | 0.2137 | 0.2497 | 1.1684 | 0.1895 | -0.3179 | 0.3876 | 0.1856 | 0.0800 | 0.1884 |
| Stacking | 0.2044 | 0.2227 | 1.0896 | 0.1895 | -0.1754 | 0.3204 | 0.1856 | 0.0384 | 0.1169 |


## P1.7 Threshold: tuned on 30% Sakar subjects, reported on 70%

Source: `results/p1_threshold_holdout.csv`

| model | rule | threshold | eval_set | f1 | precision | recall | specificity | bal_acc | acc | n_tune_subjects | n_tune_recordings | n_eval_subjects | n_eval_recordings | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | default 0.5 | 0.5000 | 70% slice | 0.7593 | 0.8338 | 0.6970 | 0.5926 | 0.6448 | 0.6704 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| logreg | F1-max on 30% slice | 0.3600 | 70% slice | 0.8660 | 0.7712 | 0.9874 | 0.1407 | 0.5641 | 0.7721 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| logreg | Youden-max on 30% slice | 0.4900 | 70% slice | 0.7719 | 0.8290 | 0.7222 | 0.5630 | 0.6426 | 0.6817 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| svm | default 0.5 | 0.5000 | 70% slice | 0.7189 | 0.7733 | 0.6717 | 0.4222 | 0.5470 | 0.6083 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| svm | F1-max on 30% slice | 0.1000 | 70% slice | 0.8425 | 0.7432 | 0.9722 | 0.0148 | 0.4935 | 0.7288 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| svm | Youden-max on 30% slice | 0.7800 | 70% slice | 0.4801 | 0.7596 | 0.3510 | 0.6741 | 0.5125 | 0.4331 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| rf | default 0.5 | 0.5000 | 70% slice | 0.7261 | 0.7669 | 0.6894 | 0.3852 | 0.5373 | 0.6121 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| rf | F1-max on 30% slice | 0.1000 | 70% slice | 0.8553 | 0.7472 | 1.0000 | 0.0074 | 0.5037 | 0.7476 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| rf | Youden-max on 30% slice | 0.5300 | 70% slice | 0.6600 | 0.7599 | 0.5833 | 0.4593 | 0.5213 | 0.5518 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| xgb | default 0.5 | 0.5000 | 70% slice | 0.7681 | 0.7710 | 0.7652 | 0.3333 | 0.5492 | 0.6554 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| xgb | F1-max on 30% slice | 0.1000 | 70% slice | 0.8385 | 0.7461 | 0.9571 | 0.0444 | 0.5008 | 0.7250 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| xgb | Youden-max on 30% slice | 0.7200 | 70% slice | 0.6744 | 0.7898 | 0.5884 | 0.5407 | 0.5646 | 0.5763 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| stack | default 0.5 | 0.5000 | 70% slice | 0.7683 | 0.7663 | 0.7702 | 0.3111 | 0.5407 | 0.6535 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| stack | F1-max on 30% slice | 0.1000 | 70% slice | 0.8553 | 0.7472 | 1.0000 | 0.0074 | 0.5037 | 0.7476 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |
| stack | Youden-max on 30% slice | 0.6800 | 70% slice | 0.6387 | 0.7860 | 0.5379 | 0.5704 | 0.5541 | 0.5461 | 75 | 225 | 177 | 531 | subjects stratified by class, train_size=0.3, seed 42 |


## P1.8 GroupKFold(subject#) inside tuning

Source: `results/p1_group_tuned.csv`

| part | model | setting | acc | f1 | auc | auc_sd | pooled_oof_auc | random_split_auc_group_tuned |
|---|---|---|---|---|---|---|---|---|
| Table III (group-tuned) | logreg | UCI random-split test, f18 | 0.5864 | 0.3077 | 0.6087 |  |  |  |
| Table V (group-tuned) | logreg | Sakar, f13 |  |  | 0.6789 |  |  |  |
| Table V (group-tuned) | logreg | Oxford, f13 |  |  | 0.7653 |  |  |  |
| Table III (group-tuned) | svm | UCI random-split test, f18 | 0.5804 | 0.1878 | 0.6160 |  |  |  |
| Table V (group-tuned) | svm | Sakar, f13 |  |  | 0.6908 |  |  |  |
| Table V (group-tuned) | svm | Oxford, f13 |  |  | 0.7037 |  |  |  |
| Table III (group-tuned) | rf | UCI random-split test, f18 | 0.8791 | 0.8621 | 0.9464 |  |  |  |
| Table V (group-tuned) | rf | Sakar, f13 |  |  | 0.5968 |  |  |  |
| Table V (group-tuned) | rf | Oxford, f13 |  |  | 0.6382 |  |  |  |
| Table III (group-tuned) | xgb | UCI random-split test, f18 | 0.9089 | 0.8976 | 0.9667 |  |  |  |
| Table V (group-tuned) | xgb | Sakar, f13 |  |  | 0.5568 |  |  |  |
| Table V (group-tuned) | xgb | Oxford, f13 |  |  | 0.6147 |  |  |  |
| Table III (group-tuned) | stack | UCI random-split test, f18 | 0.1089 | 0.0187 | 0.0445 |  |  |  |
| Table V (group-tuned) | stack | Sakar, f13 |  |  | 0.3329 |  |  |  |
| Table V (group-tuned) | stack | Oxford, f13 |  |  | 0.3459 |  |  |  |
| Table IV (nested, group-tuned) | logreg | GroupKFold 5, f18 |  |  | 0.4250 | 0.0797 | 0.3600 | 0.6087 |
| Table IV (nested, group-tuned) | svm | GroupKFold 5, f18 |  |  | 0.3746 | 0.0647 | 0.3840 | 0.6160 |
| Table IV (nested, group-tuned) | rf | GroupKFold 5, f18 |  |  | 0.4096 | 0.1463 | 0.3775 | 0.9464 |
| Table IV (nested, group-tuned) | xgb | GroupKFold 5, f18 |  |  | 0.4138 | 0.1224 | 0.3773 | 0.9667 |


## P1.8 Table IV with group tuning

Source: `results/tables/table4_group_tuned.csv`

| Learner | Random-split AUC (draft tuning) | GroupKFold AUC (draft) | Random-split AUC (group tuning) | Nested GroupKFold AUC |
|---|---|---|---|---|
| Logistic Regression | 0.6398 | 0.3768 | 0.6087 | 0.4250 |
| SVM (RBF) | 0.8958 | 0.4013 | 0.6160 | 0.3746 |
| Random Forest | 0.9493 | 0.4286 | 0.9464 | 0.4096 |
| XGBoost | 0.9719 | 0.4776 | 0.9667 | 0.4138 |


## P2.9 Identity probe (42-class subject#)

Source: `results/p2_identity_probe.csv`

| model | features | n_classes | n_train | n_test | accuracy | top5_accuracy | chance_accuracy_majority | chance_top5_most_frequent | split | chance_uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| rf | acoustic16 | 42 | 4700 | 1175 | 0.5915 | 0.8877 | 0.0289 | 0.1396 | random stratified-by-subject 80%/20%, seed 42 | 0.0238 |
| logreg | acoustic16 | 42 | 4700 | 1175 | 0.5660 | 0.8689 | 0.0289 | 0.1396 | random stratified-by-subject 80%/20%, seed 42 | 0.0238 |
| xgb | acoustic16 | 42 | 4700 | 1175 | 0.6060 | 0.9166 | 0.0289 | 0.1396 | random stratified-by-subject 80%/20%, seed 42 | 0.0238 |
| nn1 | acoustic16 | 42 | 4700 | 1175 | 0.4647 |  | 0.0289 | 0.1396 | random stratified-by-subject 80%/20%, seed 42 | 0.0238 |


## P2.11 1-NN vs XGBoost, random split

Source: `results/p2_nn1_vs_xgb.csv`

| split | model | features | hyperparameters | auc | accuracy | f1 | nn_same_subject_rate | auc_note |
|---|---|---|---|---|---|---|---|---|
| random stratified 80/20, seed 42 (same as Table III) | nn1 | f18 | k=1, euclidean, standardized | 0.8198 | 0.8221 | 0.7957 | 0.7881 | hard 0/1 scores |
| random stratified 80/20, seed 42 (same as Table III) | nn1 | acoustic16 | k=1, euclidean, standardized | 0.6794 | 0.6860 | 0.6343 | 0.4647 | hard 0/1 scores |
| random stratified 80/20, seed 42 (same as Table III) | xgb | f18 | draft-protocol GridSearch {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 200, 'subsample': 0.8} | 0.9719 | 0.9064 | 0.8944 |  |  |
| random stratified 80/20, seed 42 (same as Table III) | xgb | f18 | Table II | 0.9720 | 0.9047 | 0.8929 |  |  |


## P2.12 Permutation test (subject-block, SGKF)

Source: `results/p2_permutation_test.csv`

| learner | statistic | score | observed | n_perm | null_mean | null_sd | null_q025 | null_q975 | p_upper_null_ge_obs | p_lower_null_le_obs | p_two_sided | permutation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | mean fold AUC, SGKF 5-fold seed 42 | predict_proba | 0.4418 | 1000 | 0.5021 | 0.0935 | 0.3224 | 0.6798 | 0.7393 | 0.2617 | 0.5235 | subject-block (label sequences reassigned across subjects) |
| svm | mean fold AUC, SGKF 5-fold seed 42 | decision_function | 0.5211 | 1000 | 0.4966 | 0.0882 | 0.3258 | 0.6724 | 0.3846 | 0.6164 | 0.7692 | subject-block (label sequences reassigned across subjects) |
| rf | mean fold AUC, SGKF 5-fold seed 42 | predict_proba | 0.4112 | 1000 | 0.5031 | 0.0910 | 0.3281 | 0.6857 | 0.8462 | 0.1548 | 0.3097 | subject-block (label sequences reassigned across subjects) |
| xgb | mean fold AUC, SGKF 5-fold seed 42 | predict_proba | 0.3648 | 1000 | 0.5094 | 0.0980 | 0.3231 | 0.7040 | 0.9241 | 0.0769 | 0.1538 | subject-block (label sequences reassigned across subjects) |


## P2.10 total_UPDRS crossing 30

Source: `results/p2_updrs_crossing.csv`

| n_subjects | n_crossing_30 | n_always_0 | n_always_1 | recordings_total | recordings_in_crossing_subjects | label_switches_total |
|---|---|---|---|---|---|---|
| 42 | 11 | 21 | 10 | 5875 | 1502 | 14 |


| subject# | n_recordings | min_total_UPDRS | max_total_UPDRS | n_label1 | n_label0 | crosses_30 | n_label_switches_by_test_time | first_label | last_label |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 149 | 34.40 | 47.97 | 149 | 0 | 0 | 0 | 1.00 | 1.00 |
| 2 | 145 | 14.04 | 21.65 | 0 | 145 | 0 | 0 | 0.00 | 0.00 |
| 3 | 144 | 25.73 | 39.95 | 102 | 42 | 1 | 1 | 0.00 | 1.00 |
| 4 | 137 | 15.26 | 27.77 | 0 | 137 | 0 | 0 | 0.00 | 0.00 |
| 5 | 156 | 39.24 | 44.76 | 156 | 0 | 0 | 0 | 1.00 | 1.00 |
| 6 | 156 | 39.06 | 45.96 | 156 | 0 | 0 | 0 | 1.00 | 1.00 |
| 7 | 161 | 19.05 | 24.96 | 0 | 161 | 0 | 0 | 0.00 | 0.00 |
| 8 | 150 | 24.09 | 29.03 | 0 | 150 | 0 | 0 | 0.00 | 0.00 |
| 9 | 152 | 23.10 | 26.90 | 0 | 152 | 0 | 0 | 0.00 | 0.00 |
| 10 | 148 | 19.00 | 21.92 | 0 | 148 | 0 | 0 | 0.00 | 0.00 |
| 11 | 138 | 19.24 | 26.31 | 0 | 138 | 0 | 0 | 0.00 | 0.00 |
| 12 | 107 | 21.01 | 29.42 | 0 | 107 | 0 | 0 | 0.00 | 0.00 |
| 13 | 112 | 24.33 | 35.95 | 30 | 82 | 1 | 1 | 0.00 | 1.00 |
| 14 | 136 | 10.65 | 25.42 | 0 | 136 | 0 | 0 | 0.00 | 0.00 |
| 15 | 143 | 13.62 | 23.13 | 0 | 143 | 0 | 0 | 0.00 | 0.00 |
| 16 | 138 | 15.18 | 23.11 | 0 | 138 | 0 | 0 | 0.00 | 0.00 |
| 17 | 144 | 24.52 | 39.74 | 84 | 60 | 1 | 2 | 0.00 | 0.00 |
| 18 | 126 | 7.00 | 7.96 | 0 | 126 | 0 | 0 | 0.00 | 0.00 |
| 19 | 129 | 24.32 | 26.97 | 0 | 129 | 0 | 0 | 0.00 | 0.00 |
| 20 | 134 | 16.03 | 18.36 | 0 | 134 | 0 | 0 | 0.00 | 0.00 |
| 21 | 123 | 35.13 | 50.42 | 123 | 0 | 0 | 0 | 1.00 | 1.00 |
| 22 | 112 | 7.09 | 15.32 | 0 | 112 | 0 | 0 | 0.00 | 0.00 |
| 23 | 138 | 20.77 | 27.77 | 0 | 138 | 0 | 0 | 0.00 | 0.00 |
| 24 | 156 | 15.45 | 19.97 | 0 | 156 | 0 | 0 | 0.00 | 0.00 |
| 25 | 144 | 45.14 | 53.96 | 144 | 0 | 0 | 0 | 1.00 | 1.00 |
| 26 | 130 | 25.01 | 34.88 | 94 | 36 | 1 | 1 | 1.00 | 0.00 |
| 27 | 129 | 11.35 | 18.98 | 0 | 129 | 0 | 0 | 0.00 | 0.00 |
| 28 | 134 | 25.77 | 41.58 | 104 | 30 | 1 | 1 | 1.00 | 0.00 |
| 29 | 168 | 28.02 | 34.58 | 126 | 42 | 1 | 2 | 1.00 | 1.00 |
| 30 | 126 | 29.48 | 44.47 | 121 | 5 | 1 | 1 | 1.00 | 0.00 |
| 31 | 130 | 22.39 | 34.96 | 77 | 53 | 1 | 2 | 0.00 | 0.00 |
| 32 | 101 | 8.04 | 18.49 | 0 | 101 | 0 | 0 | 0.00 | 0.00 |
| 33 | 135 | 27.41 | 32.00 | 81 | 54 | 1 | 1 | 0.00 | 1.00 |
| 34 | 161 | 30.15 | 34.82 | 161 | 0 | 0 | 0 | 1.00 | 1.00 |
| 35 | 165 | 53.11 | 54.99 | 165 | 0 | 0 | 0 | 1.00 | 1.00 |
| 36 | 129 | 26.56 | 32.00 | 81 | 48 | 1 | 1 | 0.00 | 1.00 |
| 37 | 140 | 32.87 | 48.53 | 140 | 0 | 0 | 0 | 1.00 | 1.00 |
| 38 | 149 | 23.51 | 28.76 | 0 | 149 | 0 | 0 | 0.00 | 0.00 |
| 39 | 143 | 34.04 | 44.30 | 143 | 0 | 0 | 0 | 1.00 | 1.00 |
| 40 | 142 | 22.35 | 27.95 | 0 | 142 | 0 | 0 | 0.00 | 0.00 |
| 41 | 165 | 37.21 | 45.96 | 165 | 0 | 0 | 0 | 1.00 | 1.00 |
| 42 | 150 | 28.63 | 36.96 | 132 | 18 | 1 | 1 | 0.00 | 1.00 |


## P2.12 Overlap between the repeats of each grouped split

Source: `results/p2_split_overlap.csv`

| scheme | n_repeats | n_folds_total | n_distinct_folds | n_distinct_partitions | mean_pairwise_jaccard_same_fold_pairs |
|---|---|---|---|---|---|
| StratifiedGroupKFold(shuffle=True) | 10 | 50 | 25 | 9 | 0.581 |
| StratifiedKFold on subjects (majority label) | 10 | 50 | 50 | 10 | 0.105 |


## P2.12 StratifiedGroupKFold x10 (Table II hyper-parameters, 18 features)

Source: `results/p2_sgkf_repeated.csv`

| learner | n_folds | mean_fold_auc | sd_fold_auc | min_fold_auc | max_fold_auc | sd_of_repeat_means | min_repeat_mean | max_repeat_mean |
|---|---|---|---|---|---|---|---|---|
| logreg | 50 | 0.4804 | 0.1214 | 0.3432 | 0.7695 | 0.0374 | 0.4338 | 0.5277 |
| rf | 50 | 0.3998 | 0.0805 | 0.2176 | 0.6198 | 0.0404 | 0.3505 | 0.4727 |
| stack | 50 | 0.4781 | 0.0912 | 0.3178 | 0.6814 | 0.0360 | 0.4227 | 0.5380 |
| svm | 50 | 0.5076 | 0.0935 | 0.2876 | 0.6493 | 0.0171 | 0.4773 | 0.5386 |
| xgb | 50 | 0.3841 | 0.1127 | 0.1816 | 0.6641 | 0.0477 | 0.3330 | 0.4688 |


Pooled out-of-fold AUC per repeat:

| learner | rep0 | rep1 | rep2 | rep3 | rep4 | rep5 | rep6 | rep7 | rep8 | rep9 |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.4530 | 0.4735 | 0.4499 | 0.4945 | 0.5203 | 0.4370 | 0.4370 | 0.5171 | 0.4897 | 0.5136 |
| rf | 0.4252 | 0.3592 | 0.3636 | 0.4036 | 0.4473 | 0.3939 | 0.3939 | 0.4364 | 0.3624 | 0.4752 |
| stack | 0.4215 | 0.4632 | 0.4291 | 0.5185 | 0.4701 | 0.4702 | 0.4702 | 0.5065 | 0.5384 | 0.4844 |
| svm | 0.5170 | 0.4695 | 0.4962 | 0.4869 | 0.5361 | 0.4945 | 0.4945 | 0.5211 | 0.4866 | 0.5047 |
| xgb | 0.3880 | 0.3418 | 0.3493 | 0.4222 | 0.4517 | 0.3662 | 0.3662 | 0.4542 | 0.3646 | 0.4883 |


## P2.12 companion: 10 random subject partitions (Table II hyper-parameters, 18 features)

Source: `results/p2_subject_split_repeated.csv`

| learner | n_folds | mean_fold_auc | sd_fold_auc | min_fold_auc | max_fold_auc | sd_of_repeat_means | min_repeat_mean | max_repeat_mean |
|---|---|---|---|---|---|---|---|---|
| logreg | 50 | 0.4754 | 0.1190 | 0.2702 | 0.7609 | 0.0366 | 0.4105 | 0.5228 |
| rf | 50 | 0.4284 | 0.1277 | 0.1859 | 0.6929 | 0.0381 | 0.3783 | 0.4829 |
| stack | 50 | 0.4853 | 0.1322 | 0.1527 | 0.7211 | 0.0604 | 0.4055 | 0.5954 |
| svm | 50 | 0.4721 | 0.1067 | 0.2400 | 0.7032 | 0.0380 | 0.4223 | 0.5188 |
| xgb | 50 | 0.4038 | 0.1627 | 0.0931 | 0.7018 | 0.0386 | 0.3294 | 0.4503 |


Pooled out-of-fold AUC per repeat:

| learner | rep0 | rep1 | rep2 | rep3 | rep4 | rep5 | rep6 | rep7 | rep8 | rep9 |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.4719 | 0.4809 | 0.4000 | 0.4292 | 0.4338 | 0.5034 | 0.4637 | 0.4777 | 0.4385 | 0.5248 |
| rf | 0.4049 | 0.4571 | 0.3876 | 0.4213 | 0.4454 | 0.4021 | 0.4193 | 0.4828 | 0.3758 | 0.4278 |
| stack | 0.4550 | 0.3846 | 0.5673 | 0.5453 | 0.5064 | 0.4912 | 0.4606 | 0.4463 | 0.4143 | 0.4546 |
| svm | 0.4458 | 0.5132 | 0.4354 | 0.4403 | 0.4201 | 0.4934 | 0.4349 | 0.5024 | 0.5084 | 0.5082 |
| xgb | 0.3990 | 0.3769 | 0.3979 | 0.4112 | 0.4579 | 0.3908 | 0.3834 | 0.4410 | 0.3739 | 0.3489 |


## P2.13 Patient-level AUC (mean predicted probability per subject, SGKF OOF, 10 repeats)

Source: `results/p2_patient_level_auc.csv`

| learner | n_subjects | n_pos_majority | mean_auc_majority | sd_auc_majority | min_auc_majority | max_auc_majority | n_pos_mean_updrs | mean_auc_mean_updrs | sd_auc_mean_updrs |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 42 | 20 | 0.4536 | 0.0497 | 0.3886 | 0.5159 | 19 | 0.4538 | 0.0432 |
| rf | 42 | 20 | 0.4414 | 0.0472 | 0.3795 | 0.5273 | 19 | 0.4021 | 0.0497 |
| stack | 42 | 20 | 0.4405 | 0.0395 | 0.3773 | 0.5182 | 19 | 0.4531 | 0.0466 |
| svm | 42 | 20 | 0.5066 | 0.0249 | 0.4818 | 0.5659 | 19 | 0.4902 | 0.0293 |
| xgb | 42 | 20 | 0.4218 | 0.0533 | 0.3636 | 0.5205 | 19 | 0.3822 | 0.0568 |


## P2.13 companion: patient-level AUC, 10 random subject partitions

Source: `results/p2_subject_split_patient_auc.csv`

| learner | n_subjects | n_pos_majority | mean_auc_majority | sd_auc_majority | min_auc_majority | max_auc_majority | n_pos_mean_updrs | mean_auc_mean_updrs | sd_auc_mean_updrs |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 42 | 20 | 0.4518 | 0.0613 | 0.3500 | 0.5568 | 19 | 0.4327 | 0.0560 |
| rf | 42 | 20 | 0.4314 | 0.0542 | 0.3750 | 0.5455 | 19 | 0.3941 | 0.0544 |
| stack | 42 | 20 | 0.4641 | 0.0758 | 0.3591 | 0.5909 | 19 | 0.4755 | 0.0891 |
| svm | 42 | 20 | 0.4795 | 0.0498 | 0.4045 | 0.5318 | 19 | 0.4453 | 0.0523 |
| xgb | 42 | 20 | 0.4105 | 0.0438 | 0.3455 | 0.4841 | 19 | 0.3764 | 0.0377 |


## Definitions

- Draft protocol: random stratified 80/20 split (seed 42); GridSearchCV with StratifiedKFold(5) inner CV, scoring ROC-AUC; 13-feature models for cross-corpus; same code paths as scripts/fixed_pipeline.py and scripts/cc_coral_and_stats.py.
- GroupKFold AUC (draft): mean over 5 GroupKFold folds of clones of the random-split-tuned models.
- Primary protocol: each GridSearchCV uses GroupKFold(5) on subject#; Table IV nests that search inside every outer GroupKFold fold. CORAL and CC-CORAL refit the group-tuned SVM on aligned UCI rows (ridge fixed). DANN: lambda and learning rate chosen by mean AUC on held-out UCI patients (GroupKFold, seed 42, single-thread PyTorch), then three seeds on the full UCI training rows; DANN AUC = mean over seeds, also inside each bootstrap resample.
- All CORAL / CC-CORAL scores are raw. No score is inverted.
- GroupKFold permutation test: subject-block label permutations, GroupKFold folds, per-fold settings from the search on the real labels (not re-tuned per permutation), single-thread fits, SVM scored with decision_function.
- CORAL covariance: 'mean_centred' = sample covariance, cov() in the paper's Algorithm 1; 'as_coded' = X'X/(n-1) without subtracting the mean (scripts/cc_coral_and_stats.py lines 94-95). The row-level Tables VII and VIII use 'as_coded'; the primary protocol uses the mean-centred covariance.
- Subject-clustered bootstrap: resample subjects (Sakar 252, Oxford 32 speaker codes) with replacement, 1000 resamples; percentile 95% CI; two-sided p = 2*min(P(d<=0), P(d>=0)) with +1 smoothing.
- DeLong: paired test on the 756 Sakar recordings (recordings treated as independent).
- Prevalence-only Brier: pi(1-pi) with pi = prevalence of the evaluated corpus; BSS = 1 - Brier/that.
- ECE: 10 equal-width bins; 'ece_raw_draft_bins' reproduces the draft code (p = 1.0 not binned).
- Threshold split: Sakar subjects split 30/70 stratified by subject class (class is constant per subject).
- Group-tuned stacking: the meta-learner is fitted on subject-disjoint out-of-fold predictions; its coefficients are listed under 'Selected hyper-parameters' (negative = base ranking reversed).
- Same learner unadapted: the SVM for CORAL and CC-CORAL; for DANN the same network trained on UCI rows only (no domain loss, no target rows in batch normalisation), same learning rate, epochs and seeds.
- Holm: over the 6 main tests (3 adapted methods x 2 corpora) with patient-grouped tuning and mean-centred covariance.
- Grid median: median AUC over all settings of the grid in config.yaml (SVM, CORAL, CC-CORAL 16; LogReg 6; RF 36; XGBoost 27; DANN 6, each the mean of 3 seeds; stacking 36 x 27 x 16 = 15552 combinations of base settings). A gain at the grid median is the difference of the two medians, recomputed in every bootstrap resample. 'median_paired_delta' is the median over settings of the difference at the same setting.
- Library defaults: grouped.library_defaults in config.yaml. DANN has no library default (lambda = 1, Adam lr = 1e-3).
- Row-level column for DANN and its network: fixed settings lambda = 1, lr = 5e-4 (DANN was not tuned at row level).
- P2 learners use the hyper-parameters printed in the draft's Table II.
- StratifiedGroupKFold(shuffle=True) orders subjects by class counts before assigning folds, so its shuffle only permutes subjects with tied counts and folds recur across seeds. The companion splits the 42 subjects with StratifiedKFold(shuffle=True) on their majority label (seeds 42-51).
- XGBoost with subsample<1 gives thread-count-dependent results (row sampling is per thread); identical across repeats at a fixed thread count. All XGBoost numbers here use the library default (all 16 logical CPUs of this machine; joblib workers limit inner threads).
- DANN results also depend on the PyTorch thread count; fixed at 8 (the library default on this machine, as in the original scripts).
- Permutation test: subject-block permutation (each subject receives another subject's label sequence ordered by test_time, length-matched); statistic = mean fold AUC under StratifiedGroupKFold(5, seed 42); SVM scored with decision_function in this test.

## Figures

- `results/figures/fig2_random_vs_groupkfold.pdf`
- `results/figures/fig3_roc_regimes.pdf`
- `results/figures/fig4_kde_uci_vs_sakar.pdf`
- `results/figures/fig5_brier_same_model.pdf`
- `results/figures/fig4_calibration.pdf`
- `results/figures/fig6_threshold_holdout_svm.pdf`
- `results/figures/p2_permutation_null.pdf`
