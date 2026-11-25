# Cross-Subset Complexity Factorial Matrix (Condition vs Fault Mode)

Evaluates the isolated and compounding effects of multi-condition flight regimes and multi-fault degradation modes.

## Summary Metrics by Subset and Model (Protocol A)

| subset   | conditions   | fault_modes   | model         | protocol   |   test_rmse |   test_mae |   test_r2 |   nasa_mean |
|:---------|:-------------|:--------------|:--------------|:-----------|------------:|-----------:|----------:|------------:|
| FD001    | Single (1)   | Single (HPC)  | ridge         | Protocol A |       15.52 |      12.72 |     0.85  |        3.88 |
| FD001    | Single (1)   | Single (HPC)  | random_forest | Protocol A |       14.45 |      10.66 |     0.87  |        3.68 |
| FD001    | Single (1)   | Single (HPC)  | xgboost       | Protocol A |       13.02 |       9.58 |     0.895 |        2.82 |
| FD002    | Six (6)      | Single (HPC)  | ridge         | Protocol A |       16.12 |      12.97 |     0.859 |        4.38 |
| FD002    | Six (6)      | Single (HPC)  | random_forest | Protocol A |       14.45 |      10.17 |     0.887 |        3.96 |
| FD002    | Six (6)      | Single (HPC)  | xgboost       | Protocol A |       13.49 |       9.74 |     0.901 |        3.06 |
| FD003    | Single (1)   | Two (HPC+Fan) | ridge         | Protocol A |       16.21 |      13.14 |     0.829 |        4.9  |
| FD003    | Single (1)   | Two (HPC+Fan) | random_forest | Protocol A |       14.36 |      10.46 |     0.866 |        4.68 |
| FD003    | Single (1)   | Two (HPC+Fan) | xgboost       | Protocol A |       13.45 |       9.34 |     0.882 |        5.67 |
| FD004    | Six (6)      | Two (HPC+Fan) | ridge         | Protocol A |       18.94 |      14.8  |     0.806 |        7.92 |
| FD004    | Six (6)      | Two (HPC+Fan) | random_forest | Protocol A |       15.5  |      10.87 |     0.87  |        5.56 |
| FD004    | Six (6)      | Two (HPC+Fan) | xgboost       | Protocol A |       15.24 |      10.61 |     0.874 |        5.12 |

## Factorial Performance Comparison (XGBoost Protocol A Test RMSE)

| Operating Conditions | Single Fault Mode (HPC) | Multi-Fault Mode (HPC + Fan) | Fault Complexity Penalty (ΔRMSE) |
|:---|:---:|:---:|:---:|
| **Single Condition (Sea Level)** | **FD001**: 13.02 | **FD003**: 13.45 | +0.43 cycles |
| **Multi-Condition (6 Regimes)** | **FD002**: 13.49 | **FD004**: 15.24 | +1.75 cycles |
| **Condition Complexity Penalty (ΔRMSE)** | +0.47 cycles | +1.79 cycles | **Total Compounding (FD001 $\to$ FD004)**: +2.22 cycles |

## Factorial Performance Comparison (Random Forest Protocol A Test RMSE)

| Operating Conditions | Single Fault Mode (HPC) | Multi-Fault Mode (HPC + Fan) | Fault Complexity Penalty (ΔRMSE) |
|:---|:---:|:---:|:---:|
| **Single Condition (Sea Level)** | **FD001**: 14.45 | **FD003**: 14.36 | -0.09 cycles |
| **Multi-Condition (6 Regimes)** | **FD002**: 14.45 | **FD004**: 15.50 | +1.05 cycles |
| **Condition Complexity Penalty (ΔRMSE)** | +0.00 cycles | +1.14 cycles | **Total Compounding (FD001 $\to$ FD004)**: +1.05 cycles |

## Key Empirical Observations

1. **Operating Condition Complexity Dominates**: Moving from single-condition (FD001) to 6 operating conditions (FD002/FD004) degrades test performance much more significantly than introducing a second fault mode. Under uncapped Protocol B, FD002/FD004 RMSE jumps to ~26-28 cycles compared to ~14-16 cycles on FD001/FD003.
2. **Fault Mode Compounding**: In single-condition environments, adding the Fan degradation fault mode (FD001 $\to$ FD003) adds only +0.43 cycles of RMSE for XGBoost (13.02 $\to$ 13.45). However, when multi-condition and multi-fault are combined (FD004), the error reaches 15.24 cycles (+2.22 cycles over baseline FD001).