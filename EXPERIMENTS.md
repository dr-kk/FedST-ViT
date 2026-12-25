# Experimental inventory and results

Source: uploaded consolidated_results.csv; all 50 experiment IDs match completed_experiments.csv. Blank source fields are shown as NA, not zero. BestTop1 is the summary field, not final-round accuracy. TotalReductionPct is the recorded summary value (which may be last-round rather than cumulative); do not use it as a cumulative metric without recomputation.

## Revised and historical runs

| Run | Rounds | Best Top-1 (%) | Uplink (MiB) | Downlink (MiB) | Total (MiB) |
|---|---:|---:|---:|---:|---:|
| E11A_SEVERE_MATCHED_STU_HAA_S42_R5 | 5 | 72.25 | 1462.26 | 2663.43 | 4125.70 |
| E11B_SEVERE_ACB_MATCHED_STU_S42_R5_COLAB | 5 | 73.74 | 1462.26 | 2663.43 | 4125.70 |
| E11C_SEVERE_ACB_MATCHED_STU_HAA_S42_R5_FINAL | 5 | 72.35 | 1462.26 | 2663.43 | 4125.70 |
| E13_MAGNITUDE_G045_B05_K5_S42_R5_HYBRID_FINAL | 5 | 91.06 | 1180.38 | 2663.43 | 3843.81 |
| E13_RANDOM_G045_B05_K5_S42_R5_DESKTOP | 5 | 90.50 | 1180.38 | 2663.43 | 3843.81 |
| E13_STU_G045_B05_K5_S42_R5_COLAB | 5 | 91.43 | 1180.38 | 2663.43 | 3843.81 |
| E15A_HAA_QUALITY_ONLY_B01_G055_S42_R5_COLAB | 5 | 73.00 | 1462.26 | 2663.43 | 4125.70 |
| E15B_HAA_DIVERSITY_ONLY_B01_G055_S42_R5_COLAB | 5 | 74.30 | 1462.26 | 2663.43 | 4125.70 |
| E1A_V8_FEDAVG_B05_K5_S42_R5 | 5 | 93.11 | 2663.43 | 2663.43 | 5326.87 |
| E1B_V8_FEDST_B05_K5_S42_R5 | 5 | 89.76 | 1341.37 | 2663.43 | 4004.80 |
| E2A_V8_STU_ONLY_G055_S42_R5 | 5 | 91.15 | 1304.73 | 2663.43 | 3968.17 |
| E2B_V8_MAGNITUDE_G055_S42_R5 | 5 | 90.32 | 1293.17 | 2663.43 | 3956.61 |
| E2C_V8_RANDOM_G055_S42_R5 | 5 | 91.25 | 1432.04 | 2663.43 | 4095.48 |
| E2D_V11_RESUMED_20261206_141235 | 5 | 91.99 | 1453.91 | 2663.43 | 4117.34 |
| E3A_MATCHED_STU_RESUMED | 5 | 91.53 | 1462.26 | 2663.43 | 4125.70 |
| E3B_MATCHED_MAG_G055_S42_R5 | 5 | 91.53 | 1462.26 | 2663.43 | 4125.70 |
| E3C_MATCHED_RANDOM_G055_S42_R5 | 5 | 91.43 | 1462.26 | 2663.43 | 4125.70 |
| E4A_UCF101_FEDPROX_B05_K5_S42_R5 | 5 | 92.74 | 2663.43 | 2663.43 | 5326.87 |
| E4B_SCAFFOLD_RESTART_20261207_205943 | 5 | 94.23 | 5326.87 | 5326.87 | 10653.74 |
| E4C_UCF101_FEDNOVA_B05_K5_S42_R5 | 5 | 95.07 | 2663.44 | 2663.43 | 5326.87 |
| E5A_UCF101_HETEROFL_B05_K5_S42_R5 | 5 | 68.53 | 1133.06 | 1133.06 | 2266.13 |
| E5B_UCF101_FEDVIT_B05_K5_S42_R5 | 5 | 82.61 | 2656.03 | NA | NA |
| E5C_UCF101_EFTVIT_B05_K5_S42_R5 | 5 | 13.45 | 46948.28 | NA | NA |
| E6A_MATCHED_STU_HAA_G055_S42_R5 | 5 | 90.41 | 1462.26 | 2663.43 | 4125.70 |
| E6B_ACB_MATCHED_STU_S42_R5 | 5 | 90.13 | 1462.26 | 2663.43 | 4125.70 |
| E7E_HMDB51_FEDAVG_B05_K5_S42_R5 | 5 | 76.67 | 2659.77 | 2659.77 | 5319.54 |
| E7F_HMDB51_FEDST_B05_K5_S42_R5 | 5 | 72.55 | 1461.63 | 2659.77 | 4121.40 |
| E7G_UCF101_FEDST_B05_K5_S42_R20 | 20 | 92.83 | 5849.05 | 10653.74 | 16502.79 |
| E7H_UCF101_FEDAVG_B05_K5_S42_R20 | 20 | 93.11 | 10653.74 | 10653.74 | 21307.48 |
| E7I_UCF101_FEDST_B05_K5_S123_R5 | 5 | 87.90 | 1462.26 | 2663.43 | 4125.70 |
| E7J_UCF101_FEDAVG_B05_K5_S123_R5 | 5 | 91.06 | 2663.43 | 2663.43 | 5326.87 |
| E7K_UCF101_FEDST_B05_K5_S2026_R5 | 5 | 91.81 | 1462.26 | 2663.43 | 4125.70 |
| E7L_UCF101_FEDAVG_B05_K5_S2026_R5 | 5 | 91.99 | 2663.43 | 2663.43 | 5326.87 |
| E7M_UCF101_FEDST_B01_K5_S42_R5 | 5 | 74.21 | 1462.26 | 2663.43 | 4125.70 |
| E7N_UCF101_FEDAVG_B01_K5_S42_R5_RESUMED | 5 | 81.10 | 2663.43 | 2663.43 | 5326.87 |
| E7O_UCF101_FEDST_IID_K5_S42_R5 | 5 | 93.67 | 1462.26 | 2663.43 | 4125.70 |
| E7P_UCF101_FEDAVG_IID_K5_S42_R5 | 5 | 93.85 | 2663.43 | 2663.43 | 5326.87 |
| exp1_fedavg_k5_iid_ucf101 | 5 | 94.16 | 3015.14 | NA | NA |
| exp2b_fedstvit_k5_iid_full5 | 5 | 94.03 | NA | NA | NA |
| exp3_fedavg_beta01_k5_ucf101 | 5 | 85.41 | 2663.43 | NA | NA |
| exp3_fedavg_beta05_k5_ucf101 | 5 | 92.47 | 2663.43 | NA | NA |
| exp3_fedst_beta01_k5_ucf101 | 5 | 84.19 | 1566.72 | NA | NA |
| exp3_fedst_beta05_k5_ucf101 | 5 | 92.86 | 1628.48 | NA | NA |
| exp4_stu_acb_beta05 | 5 | 92.44 | 1632.59 | NA | NA |
| exp4_stu_beta05 | 5 | 93.52 | 1593.55 | NA | NA |
| exp5_stu_gamma030_beta05 | 5 | 93.87 | 917.61 | NA | NA |
| exp5_stu_gamma040_beta05 | 5 | 93.81 | 1056.66 | NA | NA |
| exp5_stu_gamma050_beta05 | 5 | 93.55 | 1308.63 | NA | NA |
| exp6_fedst_beta05_k10 | 5 | 93.63 | 3233.46 | NA | NA |
| exp6_fedst_beta05_k3 | 5 | 91.12 | 956.42 | NA | NA |

Historical lowercase `exp*` runs use earlier protocols; do not pool them with revised E-series results. IID rows may carry a beta default that is not used in IID partitioning. Personalized FedViT/EFTViT scores are not directly equivalent to global-model accuracy.

## Missing summary fields

FedViT and EFTViT downlink/total are absent from the consolidated export; their archived round logs contain additional fields. The manuscript reports totals of 5312.06 and 49493.17 MiB respectively. Verify from those logs rather than imputing zero.
