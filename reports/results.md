# Results

167,197 aggregated targets (124,868 LTE, 42,329 5G NR) across 1,569 cells.

## Held-out tile performance

| Model | Validation MAE (dB) | Test MAE (dB) | Test RMSE (dB) | Test R2 | vs log-distance |
| --- | --- | --- | --- | --- | --- |
| Group median | 11.39 | 10.92 | 13.58 | 0.278 | -22.7% |
| 3GPP UMa | 10.63 | 10.30 | 13.14 | 0.324 | -15.7% |
| Log-distance | 8.95 | 8.90 | 11.10 | 0.518 | reference |
| XGBoost (served) | 6.81 | 6.68 | 8.77 | 0.699 | +24.9% |
| LinkProfileNet | 6.89 | 7.06 | 9.28 | 0.663 | +20.7% |

## Paired improvement estimate

Paired tile bootstrap of XGBoost against the log-distance baseline: 2.22 dB better, 95% CI 1.84 to 2.61 dB, ahead in 100.0% of resamples.

## Uncertainty

The 90% interval is calibrated on a split that neither early stopping nor model selection touched. It covers 90.4% of held-out targets, mean width 29.1 dB.

## 5G beam selection

At 996 held-out locations where more than one SSB beam is visible (4.0 on average):

| Strategy | Correct beam | Mean RSRP given up (dB) |
| --- | --- | --- |
| Lowest beam index | 43.9% | 3.63 |
| Always beam 0 | 43.9% | 3.63 |
| Log-distance | 41.4% | 3.97 |
| XGBoost | 51.0% | 2.83 |
| LinkProfileNet | 43.8% | 3.47 |

## Where the error sits, XGBoost on held-out tiles

Distance and obstruction bins are quartiles of the validation split, so the groups do not depend on test values.

### By radio technology

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| LTE | 6.84 | 9.03 | 12,533 |
| NR | 6.23 | 7.98 | 4,395 |

### By operator

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| A | 6.01 | 7.85 | 12,059 |
| B | 6.46 | 8.20 | 1,223 |
| C | 8.97 | 11.43 | 3,646 |

### By band

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| B1 | 8.20 | 10.74 | 1,054 |
| B20 | 6.44 | 8.41 | 2,993 |
| B3 | 6.33 | 8.35 | 5,953 |
| B7 | 7.42 | 9.87 | 1,655 |
| B8 | 8.93 | 11.26 | 878 |
| n1 | 11.19 | 12.37 | 48 |
| n78 | 6.17 | 7.92 | 4,347 |

### By link distance (m)

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| (16.33, 224.89] | 7.74 | 10.00 | 3,213 |
| (224.89, 411.652] | 7.61 | 9.80 | 3,719 |
| (411.652, 745.69] | 6.27 | 8.25 | 5,126 |
| (745.69, 9239.034] | 5.70 | 7.51 | 4,870 |

### By blocked fraction of the path

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| (-1e-09, 0.0484] | 5.82 | 7.61 | 5,469 |
| (0.0484, 0.129] | 6.27 | 8.40 | 3,997 |
| (0.129, 0.226] | 7.04 | 9.07 | 4,040 |
| (0.226, 0.855] | 8.11 | 10.41 | 3,422 |

### By SSB beam

| Group | Test MAE (dB) | RMSE (dB) | Targets |
| --- | --- | --- | --- |
| 0 | 6.48 | 8.29 | 860 |
| 1 | 6.81 | 8.68 | 749 |
| 2 | 6.47 | 8.32 | 695 |
| 3 | 5.78 | 7.49 | 720 |
| 4 | 5.81 | 7.42 | 672 |
| 5 | 5.89 | 7.47 | 699 |
| none | 6.84 | 9.03 | 12,533 |

## What the city model contributes

Gradient-boosted models trained on progressively richer feature sets.

| Feature set | Test MAE (dB) |
| --- | --- |
| geometry only | 8.82 |
| geometry plus sector | 7.91 |
| geometry plus city model | 6.73 |
| plus cell calibration | 6.73 |

## Finding weak coverage

Treating RSRP below -110 dBm as weak coverage (4,668 targets, 27.6% of the held-out set):

| Model | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| Group median | 0.000 | 0.000 | 0.000 | 0.781 |
| 3GPP UMa | 0.662 | 0.576 | 0.616 | 0.843 |
| Log-distance | 0.728 | 0.391 | 0.508 | 0.875 |
| XGBoost | 0.785 | 0.689 | 0.734 | 0.923 |
| LinkProfileNet | 0.772 | 0.677 | 0.721 | 0.913 |

## Transmitters the model has never seen

The primary split holds out locations: 1,094 of its 1,104 test cells also appear in training, while 66 test targets come from 10 unseen cells. Repartitioning by cell instead - 341 held-out cells, 39,052 targets - the tree model reaches 6.76 dB MAE against 8.64 dB for the log-distance baseline. This experiment holds out transmitters but not locations, so it answers 'a new cell in a surveyed area', not 'a new cell in unmapped ground'.

## Fitted path loss

Least-squares slopes of the log-distance baseline, per technology and band. A slope near -20 dB/decade is free space; steeper means the city is absorbing more.

| Group | Slope (dB per decade) | Sector term (dB) |
| --- | --- | --- |
| LTE B1 | -21.8 | +7.55 |
| LTE B20 | -23.3 | +6.96 |
| LTE B3 | -26.4 | +7.94 |
| LTE B7 | -24.3 | +7.98 |
| LTE B8 | -20.4 | +7.82 |
| NR n1 | -26.7 | +6.13 |
| NR n78 | -18.4 | +1.53 |
| pooled | -26.7 | +6.13 |

## Most useful features

| Feature | Test MAE increase when shuffled (dB) |
| --- | --- |
| log10_distance | 3.65 |
| frequency_mhz | 2.82 |
| azimuth_diff_cos | 1.63 |
| cell_calibration_db | 0.84 |
| elevation_angle_deg | 0.67 |
| weighted_obstruction_m | 0.59 |
| receiver_terrain_m | 0.45 |
| min_fresnel_ratio | 0.44 |
| azimuth_diff_sin | 0.32 |
| elevation_delta_m | 0.30 |
