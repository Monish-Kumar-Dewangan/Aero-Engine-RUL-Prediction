# Academic Report Template: Aero-Engine Remaining Useful Life Prediction

**Course**: INT395 Supervised Learning  
**Project Reference**: SIH26054 (UAV Piston Digital Twin Proxy Benchmark)  
**Dataset**: NASA C-MAPSS Turbofan Engine Degradation Simulation (FD001–FD004)  
**Date**: November 2026  

---

## 1. Title & Abstract
- **Title**: Multivariate Sliding-Window Regression for Remaining Useful Life Estimation of Turbofan Engines on the NASA C-MAPSS Benchmark
- **Abstract**:
  - Supervised degradation regression from multivariate time-series telemetry across all four C-MAPSS benchmarks (FD001–FD004).
  - Causal sliding-window feature extraction (window $W=30$, edge-padded, 6 temporal statistics: mean, std, min, max, slope, last value across retained sensors).
  - Preprocessing: Per-regime clustering and normalization (K-Means with $K=1$ or $K=6$); invariant sensor filtering ($\sigma \le 10^{-6}$).
  - Label formulation: Piecewise linear RUL target capped at $RUL_{cap} = 125$ cycles.
  - Empirical evaluation: Predeclared parsimony selection rule ($\tau$ CV tolerance). Protocol A (capped, primary) and Protocol B (uncapped, diagnostic).
  - Methodological integrity: FD001 and FD003 test numbers reported as exploratory; FD002 and FD004 reported as confirmatory.

---

## 2. Problem Statement & Scope
- **Task**: Predict component Remaining Useful Life (RUL) in operating cycles prior to functional failure.
- **Scope & Honesty**:
  - The dataset is simulated via NASA C-MAPSS (turbofan engines), serving as a benchmark proxy for aero propulsion systems.
  - Prototype demonstration: Research and decision-support prototype, not an airworthiness certified system.
  - Anti-leakage guarantees: Engine-level disjoint splits (`GroupKFold`), preprocessor fitted strictly on training engines, test set inspected once for final reporting.

---

## 3. Dataset & Preprocessing
- **Benchmark Subsets**:
  - **FD001**: Single operating condition, single failure mode (HPC degradation). 100 training engines (20,631 cycles), 100 test engines (13,096 cycles).
  - **FD002**: Six operating conditions, single failure mode (HPC degradation). 260 training engines (53,759 cycles), 259 test engines (33,991 cycles).
  - **FD003**: Single operating condition, two failure modes (HPC degradation + Fan degradation). 100 training engines (24,720 cycles), 100 test engines (16,596 cycles).
  - **FD004**: Six operating conditions, two failure modes (HPC degradation + Fan degradation). 249 training engines (61,249 cycles), 248 test engines (41,214 cycles).
- **Sensor Filtering**:
  - Out of 21 sensors, constant sensors are dropped due to within-cluster standard deviation ($\sigma \le 10^{-6}$).
  - FD001 retains 15 sensors (6 dropped: s1, s5, s10, s16, s18, s19) $\times$ 6 statistics = 90 features.
  - FD002 retains 17 sensors (4 dropped: s1, s5, s18, s19) $\times$ 6 statistics = 102 features.
  - FD003 retains 16 sensors (5 dropped: s1, s5, s16, s18, s19; s10 informative) $\times$ 6 statistics = 96 features.
  - FD004 retains 17 sensors (4 dropped: s1, s5, s18, s19) $\times$ 6 statistics = 102 features.

---

## 4. Modeling & Predeclared Model Selection
- **Evaluated Regressors**:
  - Ridge Regression (linear benchmark)
  - Random Forest (non-linear ensemble, 200 trees, `min_samples_leaf=5`)
  - XGBoost (gradient boosted trees, early stopping on validation cuts)
  - Dummy Mean (reference baseline: predicts training label mean)
- **Selection Heuristic**:
  - Validation-cut RMSE evaluated on held-out validation pool (20% engines).
  - Cross-validation standard deviation tolerance: $\tau = 1.658$ cycles (FD001), $\tau = 1.284$ cycles (FD002), $\tau = 1.416$ cycles (FD003), $\tau = 0.985$ cycles (FD004).
  - Parsimony hierarchy: `ridge` $\prec$ `random_forest` $\prec$ `xgboost`.
  - Outcomes: `random_forest` selected for FD001, FD003, FD004; `ridge` selected for FD002 (val-cut 17.518 vs XGBoost 16.984 is within $\tau=1.284$).

---

## 5. Experimental Results: FD001 Benchmark (EXPLORATORY)
- **Protocol A (Capped Truth, Primary - 100 test engines)**:
  - Dummy Mean: RMSE 41.94 cycles, MAE 34.83 cycles, $R^2$ -0.095, NASA mean 333.55
  - Ridge Regression: RMSE 15.52 cycles, MAE 12.72 cycles, $R^2$ 0.850, NASA mean 3.88
  - Random Forest (winner): RMSE 14.45 cycles, MAE 10.66 cycles, $R^2$ 0.870, NASA mean 3.68
  - XGBoost: RMSE 13.02 cycles, MAE 9.58 cycles, $R^2$ 0.895, NASA mean 2.82
- **Protocol B (Uncapped Diagnostic - 100 test engines)**:
  - Random Forest: RMSE 15.54 cycles, MAE 11.73 cycles, $R^2$ 0.860
  - XGBoost: RMSE 14.20 cycles, MAE 10.65 cycles, $R^2$ 0.883

---

## 6. Experimental Results: FD002 Benchmark (CONFIRMATORY)
- **Protocol A (Capped Truth, Primary - 259 test engines)**:
  - Dummy Mean: RMSE 44.93 cycles, MAE 38.14 cycles, $R^2$ -0.095, NASA mean 446.29
  - Ridge Regression (winner): RMSE 16.12 cycles, MAE 12.97 cycles, $R^2$ 0.859, NASA mean 4.38
  - Random Forest: RMSE 14.45 cycles, MAE 10.17 cycles, $R^2$ 0.887, NASA mean 3.97
  - XGBoost: RMSE 13.49 cycles, MAE 9.74 cycles, $R^2$ 0.901, NASA mean 3.06
- **Protocol B (Uncapped Diagnostic - 259 test engines)**:
  - Ridge Regression: RMSE 28.85 cycles, MAE 20.47 cycles, $R^2$ 0.712, NASA mean 42.29
  - Random Forest: RMSE 27.27 cycles, MAE 17.67 cycles, $R^2$ 0.743, NASA mean 39.79
  - XGBoost: RMSE 26.43 cycles, MAE 17.23 cycles, $R^2$ 0.759, NASA mean 29.70

---

## 7. Experimental Results: FD003 Benchmark (EXPLORATORY - Multi-Fault Robustness)
- **Protocol A (Capped Truth, Primary - 100 test engines)**:
  - Dummy Mean: RMSE 43.70 cycles, MAE 36.44 cycles, $R^2$ -0.245, NASA mean 576.87
  - Ridge Regression: RMSE 16.21 cycles, MAE 13.14 cycles, $R^2$ 0.829, NASA mean 4.90
  - Random Forest (winner): RMSE 14.36 cycles, MAE 10.46 cycles, $R^2$ 0.866, NASA mean 4.68
  - XGBoost: RMSE 13.45 cycles, MAE 9.34 cycles, $R^2$ 0.882, NASA mean 5.67
- **Protocol B (Uncapped Diagnostic - 100 test engines)**:
  - Random Forest: RMSE 16.17 cycles, MAE 12.02 cycles, $R^2$ 0.847
  - XGBoost: RMSE 15.05 cycles, MAE 10.90 cycles, $R^2$ 0.868

---

## 8. Experimental Results: FD004 Benchmark (CONFIRMATORY - Multi-Regime & Multi-Fault)
- **Protocol A (Capped Truth, Primary - 248 test engines)**:
  - Dummy Mean: RMSE 45.57 cycles, MAE 38.06 cycles, $R^2$ -0.124, NASA mean 664.04
  - Ridge Regression: RMSE 18.94 cycles, MAE 14.80 cycles, $R^2$ 0.806, NASA mean 7.92
  - Random Forest (winner): RMSE 15.50 cycles, MAE 10.87 cycles, $R^2$ 0.870, NASA mean 5.56
  - XGBoost: RMSE 15.24 cycles, MAE 10.61 cycles, $R^2$ 0.874, NASA mean 5.12
- **Protocol B (Uncapped Diagnostic - 248 test engines)**:
  - Ridge Regression: RMSE 30.61 cycles, MAE 23.49 cycles, $R^2$ 0.685, NASA mean 30.26
  - Random Forest: RMSE 27.46 cycles, MAE 19.56 cycles, $R^2$ 0.746, NASA mean 21.09
  - XGBoost: RMSE 27.14 cycles, MAE 19.31 cycles, $R^2$ 0.752, NASA mean 19.94

---

## 9. Statistical Evidence & Multi-Seed Robustness (FD001)
- **Multi-Seed Stability (5 seeds: 42, 101, 2024, 7, 999)**:
  - Validation Cuts (`val_cut`):
    - XGBoost: RMSE $13.62 \pm 0.93$ cycles, MAE $9.32 \pm 0.72$ cycles, NASA mean $3.63 \pm 0.87$
    - Random Forest: RMSE $14.56 \pm 0.93$ cycles, MAE $9.92 \pm 0.84$ cycles, NASA mean $4.90 \pm 1.39$
    - Ridge: RMSE $15.89 \pm 1.05$ cycles, MAE $12.39 \pm 0.89$ cycles, NASA mean $4.38 \pm 0.77$
  - Test Set (`test_last_window`, Protocol A):
    - XGBoost: RMSE $13.35 \pm 0.14$ cycles, MAE $9.75 \pm 0.10$ cycles, NASA mean $2.87 \pm 0.12$
    - Random Forest: RMSE $14.60 \pm 0.20$ cycles, MAE $10.74 \pm 0.15$ cycles, NASA mean $3.87 \pm 0.20$
    - Ridge: RMSE $15.52 \pm 0.00$ cycles, MAE $12.72 \pm 0.00$ cycles, NASA mean $3.88 \pm 0.00$
- **Paired Bootstrap Analysis (Random Forest vs XGBoost, 2,000 resamples)**:
  - Full sample point difference ($\text{RMSE}_{RF} - \text{RMSE}_{XGB}$): $1.432$ cycles.
  - Bootstrap mean difference: $1.449$ cycles ($\sigma = 0.627$).
  - 95% Confidence Interval: $[0.251, 2.664]$ cycles.
  - Interpretation: While the interval is strictly positive on the 100-engine test sample, the point difference of 1.43 cycles is within the cross-validation fold standard deviation ($\tau = 1.66$ cycles). Under the predeclared parsimony principle, Random Forest is preferred due to lower algorithmic complexity.

---

## 10. Error Dynamics & Late-Prediction Bias
- **Observed History Length Error Evolution**:
  - Early cycles ($h \le 40$): Error bounded by $RUL_{cap}$ (RMSE ~8.7–9.5 cycles, MAE ~7.0 cycles).
  - Mid-life cycles ($h \approx 80–120$): RMSE stabilizes between 13.0 and 16.5 cycles.
  - Near-failure ($h \ge 160$): MAE converges to 4.9 cycles on engines with $RUL_{true} \le 30$.
- **Late-Prediction Tendency & Asymmetric Loss**:
  - Across the 100 test engines under Protocol A (`rul_pred > rul_true_capped`), 66 engines (Random Forest), 66 engines (XGBoost), and 58 engines (Ridge) exhibit positive error (predicted late).
  - Because late predictions delay maintenance and risk functional failure, the exponential NASA asymmetric penalty ($e^{d/10}-1$ vs $e^{-d/13}-1$) punishes these overestimates severely.

---

## 11. Conclusion & Maintenance Decision Support
- The test-driven pipeline demonstrates that classical multivariate windowing with parsimonious ensembles provides competitive accuracy on C-MAPSS benchmarks without lookahead leakage.
- The single research dashboard (`app/streamlit_app.py`) provides end-to-end transparent verification, interactive single-engine trajectory inference, and methodology audits.
