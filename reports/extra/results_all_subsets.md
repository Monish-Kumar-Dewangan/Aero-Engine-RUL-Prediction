# Master Results Table: All Four C-MAPSS Subsets

> **Methodological Status Note:**
> - **FD001 & FD003:** Test sets were evaluated repeatedly during initial exploration; all test numbers are strictly **EXPLORATORY**.
> - **FD002 & FD004:** Test sets were evaluated exactly once in the Phase 1 confirmatory run; test numbers represent **CONFIRMATORY** evidence.

## Summary by Subset

### FD001 (EXPLORATORY)
- **Test Engines:** 100 (True RUL > 125 cap: 11)
- **Sensors Kept:** 15 (Total Features per Window: 90)
- **CV Tolerance (Mean CV Cut RMSE Std):** 1.658
- **Predeclared Selection Rule Winner:** `random_forest`
- **Empirical Lowest Test RMSE Model:** `xgboost`

| Model         |   Val-Cut RMSE |   CV-OOF RMSE |   Test A RMSE |   Test A MAE |   Test A R² |   Test A NASA |   Test B RMSE |   Test B MAE |   Test B R² |   Test B NASA |
|:--------------|---------------:|--------------:|--------------:|-------------:|------------:|--------------:|--------------:|-------------:|------------:|--------------:|
| dummy_mean    |         42.328 |        41.383 |        41.942 |       34.83  |      -0.095 |       333.545 |        43.067 |       35.9   |      -0.074 |       336.292 |
| ridge         |         17.198 |        16.527 |        15.516 |       12.721 |       0.85  |         3.882 |        16.951 |       13.791 |       0.834 |         4.456 |
| random_forest |         15.18  |        17.111 |        14.447 |       10.664 |       0.87  |         3.676 |        15.539 |       11.734 |       0.86  |         3.994 |
| xgboost       |         13.537 |        15.075 |        13.015 |        9.579 |       0.895 |         2.815 |        14.199 |       10.649 |       0.883 |         3.125 |

### FD002 (CONFIRMATORY)
- **Test Engines:** 259 (True RUL > 125 cap: 57)
- **Sensors Kept:** 17 (Total Features per Window: 102)
- **CV Tolerance (Mean CV Cut RMSE Std):** 1.284
- **Predeclared Selection Rule Winner:** `ridge`
- **Empirical Lowest Test RMSE Model:** `xgboost`

| Model         |   Val-Cut RMSE |   CV-OOF RMSE |   Test A RMSE |   Test A MAE |   Test A R² |   Test A NASA |   Test B RMSE |   Test B MAE |   Test B R² |   Test B NASA |
|:--------------|---------------:|--------------:|--------------:|-------------:|------------:|--------------:|--------------:|-------------:|------------:|--------------:|
| dummy_mean    |         41.523 |        41.946 |        44.929 |       38.142 |      -0.095 |       446.293 |        54.083 |       45.636 |      -0.011 |       591.619 |
| ridge         |         17.518 |        18.88  |        16.123 |       12.972 |       0.859 |         4.375 |        28.849 |       20.466 |       0.712 |        42.29  |
| random_forest |         18.493 |        18.914 |        14.452 |       10.173 |       0.887 |         3.965 |        27.272 |       17.667 |       0.743 |        39.786 |
| xgboost       |         16.984 |        17.593 |        13.492 |        9.739 |       0.901 |         3.059 |        26.428 |       17.234 |       0.759 |        29.696 |

### FD003 (EXPLORATORY)
- **Test Engines:** 100 (True RUL > 125 cap: 15)
- **Sensors Kept:** 16 (Total Features per Window: 96)
- **CV Tolerance (Mean CV Cut RMSE Std):** 1.416
- **Predeclared Selection Rule Winner:** `random_forest`
- **Empirical Lowest Test RMSE Model:** `xgboost`

| Model         |   Val-Cut RMSE |   CV-OOF RMSE |   Test A RMSE |   Test A MAE |   Test A R² |   Test A NASA |   Test B RMSE |   Test B MAE |   Test B R² |   Test B NASA |
|:--------------|---------------:|--------------:|--------------:|-------------:|------------:|--------------:|--------------:|-------------:|------------:|--------------:|
| dummy_mean    |         42.436 |        40.992 |        43.7   |       36.443 |      -0.245 |       576.869 |        45.07  |       38.003 |      -0.185 |       579.496 |
| ridge         |         16.482 |        17.302 |        16.207 |       13.144 |       0.829 |         4.904 |        17.99  |       14.704 |       0.811 |         5.692 |
| random_forest |         14.844 |        15.877 |        14.357 |       10.464 |       0.866 |         4.684 |        16.175 |       12.024 |       0.847 |         5.31  |
| xgboost       |         13.996 |        14.989 |        13.448 |        9.335 |       0.882 |         5.668 |        15.048 |       10.895 |       0.868 |         6.115 |

### FD004 (CONFIRMATORY)
- **Test Engines:** 248 (True RUL > 125 cap: 67)
- **Sensors Kept:** 17 (Total Features per Window: 102)
- **CV Tolerance (Mean CV Cut RMSE Std):** 0.985
- **Predeclared Selection Rule Winner:** `random_forest`
- **Empirical Lowest Test RMSE Model:** `xgboost`

| Model         |   Val-Cut RMSE |   CV-OOF RMSE |   Test A RMSE |   Test A MAE |   Test A R² |   Test A NASA |   Test B RMSE |   Test B MAE |   Test B R² |   Test B NASA |
|:--------------|---------------:|--------------:|--------------:|-------------:|------------:|--------------:|--------------:|-------------:|------------:|--------------:|
| dummy_mean    |         42.943 |        40.996 |        45.565 |       38.059 |      -0.124 |       664.035 |        54.902 |       46.753 |      -0.014 |       764.85  |
| ridge         |         18.396 |        19.634 |        18.944 |       14.796 |       0.806 |         7.92  |        30.614 |       23.489 |       0.685 |        30.258 |
| random_forest |         17.218 |        17.702 |        15.498 |       10.867 |       0.87  |         5.56  |        27.463 |       19.56  |       0.746 |        21.094 |
| xgboost       |         16.432 |        16.536 |        15.24  |       10.614 |       0.874 |         5.117 |        27.137 |       19.308 |       0.752 |        19.939 |
