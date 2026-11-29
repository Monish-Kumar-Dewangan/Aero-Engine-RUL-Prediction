# Aero-Engine Degradation / RUL Prediction (INT395 Supervised Learning)

Predict the remaining useful life (RUL), in flight cycles, of a jet engine from multivariate sensor histories.
Models: Ridge, Random Forest, XGBoost (optional 1D-CNN / LSTM), plus a `dummy_mean` reference.
Project reference: SIH26054 (see "Scope and honesty").

## Scope and honesty
- **The data is SIMULATED.** NASA C-MAPSS comes from an engine simulation model, not from engines in service.
  Results show how the method behaves on a benchmark, not how it would behave on a real fleet.
- **Engine type.** The university topic describes aero-engine RUL. The SIH26054 statement as listed on a community
  archive of the portal (not the official portal) describes an aero PISTON engine digital twin for UAVs and lists no
  dataset. C-MAPSS models a TURBOFAN, so it is a proxy. Confirm with your faculty that this is acceptable.
- **Prototype only.** The demo is a research / decision-support prototype, not a certified maintenance system.
- **Results below are from saved experiments across all four C-MAPSS subsets (FD001–FD004) in this workspace**,
  independently recalculated from their prediction CSVs. See `docs/audit/FINAL_AUDIT_V2.md`, `docs/audit/FINAL_AUDIT_REPORT.md`, and `reports/extra/results_all_subsets.md`
  for verification details and methodological status.
- What was verified, and what was not, is in `docs/audit/FINAL_AUDIT_V2.md` and `docs/audit/FINAL_AUDIT_REPORT.md`.

## Dataset
NASA C-MAPSS "Turbofan Engine Degradation Simulation Data Set", subsets FD001 to FD004. The data is not shipped and
not downloaded automatically: follow `DATASET_SETUP.md` (file names, where to put them, how to confirm).

## Setup (once)
The project was verified on Windows with Python 3.13.1 (see `docs/audit/FINAL_AUDIT_REPORT.md` and `docs/audit/FINAL_AUDIT_V2.md`). macOS is unverified.

Linux / macOS (not verified in this audit):
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
`requirements.lock.txt` records a prior Ubuntu Linux (Python 3.13.18) environment (`nvidia-nccl-cu13` plus 14 package diffs vs a fresh `pip install -r requirements.txt` on Windows Python 3.13.1) and does not match the verified Windows environment; see `docs/audit/FINAL_AUDIT_V2.md`. `tabulate` is included in `requirements.txt` and packages are pinned to the verified Windows versions
also recorded in `docs/audit/FINAL_AUDIT_REPORT.md`. **PyTorch is OPTIONAL and not in `requirements.txt`:** the pipeline, dashboard, and standard test suite run without it; it is only needed for the optional PyTorch tests (`tests/test_deep_models.py`, plus one optional test each in `test_no_leakage.py` and `test_predict.py`), `scripts/deep_models_study.py`, or if you set `deep.enabled: true` in `config.yaml`.

## Run
Download all four subsets (12 files total: 3 per subset — `train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt` for `FD001`–`FD004`) into `data/raw/` first (see `DATASET_SETUP.md`). These commands were run on the current Windows workspace; macOS is unverified:
```
python scripts/check_data.py             # are the files there?
python scripts/label_shuffle_check.py    # sanity check: a model must NOT learn from shuffled labels
python scripts/run_pipeline.py           # check_data -> train -> evaluate -> error_analysis -> visualize
streamlit run app/streamlit_app.py       # primary 8-section research dashboard (or double-click run_dashboard.bat)
python -m pytest tests                   # test suite: 518 tests passing (synthetic data, needs no download)
```
Each step also runs alone: `python -m src.train`, `python -m src.evaluate`, `python -m src.error_analysis`,
`python -m src.visualize`. Resume after a failure with `python scripts/run_pipeline.py --from evaluate`.
Without data or trained models these commands stop with a message and a non-zero exit code; they never write metrics.

## Defaults (all configurable in `config.yaml`, no code change needed)
| Setting | Default | Meaning |
|---|---|---|
| `subset` | FD001 | Subset used first; FD002 to FD004 are the harder ones |
| `rul_cap` | 125 | Training RUL is capped here (a literature convention, not part of the dataset) |
| `window_size` | 30 | Cycles per sliding window |
| `val_fraction` | 0.2 | Share of training engines in the validation pool |
| `cv_folds` | 5 | GroupKFold folds inside the CV pool |
| `seed` | 42 | One seed for every random generator |

## Method in brief
- **Label.** RUL = last cycle of the engine minus the current cycle, capped at `rul_cap`. Test engines get their truth
  from `RUL_FDxxx.txt` (paired with test engines in ascending unit-id order: a community convention).
- **Features.** Only selected, normalised sensors. unit_id, cycle and RUL are never features. A window is the last
  `window_size` cycles of one engine (causal, edge-padded at the start). Per sensor: mean, std, min, max, slope, last.
- **Splits are by engine, never by row.** A validation pool and a CV pool are separated first.
- **Predeclared model-selection rule (Rule v1)** (`src/selection.py`), fixed BEFORE any result existed: the best model has the
  lowest validation-cut RMSE; every model within a tolerance (the mean CV standard deviation) counts as tied; the
  simplest of them in `selection.complexity_order` wins. Reference models (`dummy_mean`) are never ranked.
  - Outcome: Picks `random_forest` on FD001, FD003, FD004 and `ridge` on FD002.
- **Statistical Audit & Alternative Selection Rule v2 (Post-hoc, Exploratory)** (`src/selection_v2.py`, `docs/SELECTION_RULE_NOTE.md`):
  - Auditing revealed that v1's small validation pool (20-52 engines) and wide fold-std tolerance band ($\tau=1.28$ on FD002)
    erroneously admitted Ridge into the eligible set, despite Ridge being the worst test model on FD002 (uncapped RMSE 28.85 vs XGBoost 26.43; capped Protocol A RMSE 16.12 vs 13.49).
  - Rule v2 uses strictly train-side 5-fold CV out-of-fold cuts over the full 80% CV pool and the standard 1-SE rule ($\tau = \sigma_{\text{CV}} / \sqrt{5}$).
  - Outcome: Decisively selects `xgboost` across all four subsets in a post-hoc audit designed after test outcomes were known.
  - Status: Rule v2 is documented strictly side-by-side as exploratory; Rule v1 remains the predeclared default.
- **Leakage controls.**
  - Preprocessing is fitted on training engines only: once for selection, a fresh one per CV fold, a fresh one for the
    final model.
  - Only `src/evaluate.py`, `scripts/make_samples.py` and `src/data_loader.py` may contain the test-loading function
    names; `tests/test_no_leakage.py` scans `src/` and `scripts/` for them.
  - The test files are read once, at the end, to report. Model choice uses validation and CV only.

## Evaluation protocols and units
- **Protocol A (primary):** truth = min(RUL file, cap) against clipped predictions.
- **Protocol B:** uncapped truth, to show what the cap hides.
- **Evaluation units** (never mixed in one comparison): `test_last_window` (official test, the final observed window of
  each engine), `val_cut` and `val_window` (validation engines), `cv_oof_cut` and `cv_oof_window` (out-of-fold CV
  engines). The validation and CV units use training engines only; `val_cut`, `val_window` and `cv_oof_*` rows have
  protocol "n/a". `dummy_mean` is a reference row.
- **Error convention:** error = predicted - true; positive means predicted late (the risky direction).
- **Metrics:** MAE, RMSE, R2 and the NASA asymmetric score. Compare the score across sets of different size with
  `nasa_score_mean` only; `nasa_score_sum` grows with the number of samples.
- The validation-cut estimate is optimistic: the same cuts also drove early stopping and model selection.

## WARNING: reusing the test set
The official test result is reliable only if you look at it once. If you change code, features, settings or models
after seeing the test numbers, those numbers become optimistic, because you have tuned to them. Do not choose models
by test score. If you do change anything after looking, write it down in the report section
"Changes made after viewing test results".

## Where things are
| Path | Content |
|---|---|
| `config.yaml`, `src/config.py` | All settings and their validation |
| `src/data_loader.py` | File reading, RUL labels, engine-level splits, test-truth alignment |
| `src/preprocessing.py` | Operating-condition clusters, per-cluster sensor z-scores |
| `src/features.py` | Causal sliding windows, window statistics, simulated cut points |
| `src/models.py`, `src/deep_models.py` | Ridge / Random Forest / XGBoost, optional CNN / LSTM |
| `src/train.py`, `src/selection.py` | Training, cross-validation, the predeclared selection rule |
| `src/evaluate.py` | The only place the official test files are scored |
| `src/error_analysis.py`, `src/visualize.py` | Early-failure error analysis and figures |
| `src/predict.py`, `app/streamlit_app.py` | Prediction service and primary 8-section research dashboard |
| `docs/README.md`, `docs/audit/PROJECT_MANIFEST.md` | Documentation index and complete shipped-vs-generated manifest |
| `models/<subset>/`, `reports/metrics/`, `reports/figures/` | Compact archive ships `ridge`/`xgboost`/`dummy_mean` models, small metric CSVs, `reports/extra/`, screenshots, and `< 400 KB` FD001 plots. It omits `random_forest.joblib` (~225.6 MB across all 4 subsets), large window CSVs, and `>= 400 KB` / `FD002`–`FD004` PNGs (`sensor_trends_FD001.png`, `history_length_error_FD001.png`), so the dashboard defaults to `xgboost` in the zip; saved `.joblib` models were originally serialized with `scikit-learn 1.8.0` (`InconsistentVersionWarning` under `1.9.1`). Rebuild `random_forest.joblib`, window CSVs, and all plots locally with `python scripts/run_pipeline.py --subset <FDxxx>` (after placing raw files in `data/raw/`). |

`src/visualize.py` produces nine figure families: engine lifetime distribution, capped-label example, sensor/RUL
correlations, sensor trends, predicted-vs-true, residual distribution, error by RUL bin, engine trajectories, and model
comparison. The first four use training data only; result plots read saved predictions and metrics. In the compact archive (`scripts/build_zip.py`), the `< 400 KB` FD001 plots, screenshots, and explainability charts ship directly, while `>= 400 KB` plots (`sensor_trends_FD001.png`, `history_length_error_FD001.png`) and `FD002`–`FD004` charts are generated locally by `python scripts/run_pipeline.py` (or `python scripts/history_length_study.py`).

## Results

Results across all four C-MAPSS subsets, cap 125, 30-cycle windows, seed 42. Metrics were independently recalculated from saved predictions. Protocol A uses capped truth; Protocol B uses uncapped truth.

> **Methodological Status Note:**
> - **FD001 & FD003:** Test sets were evaluated repeatedly during initial development; all test numbers are strictly **EXPLORATORY**.
> - **FD002 & FD004:** Test sets were viewed **twice**: first in the Phase 1 confirmatory run under frozen `v1` (`reports/test_view_log.md`) and a second time in the Part 3 exploratory `v2` evaluation. Phase 1 baseline `v1` test numbers represent the original **CONFIRMATORY** evidence; `v2` test numbers are **EXPLORATORY**.

### Summary Across Subsets
- **FD001 (Exploratory):** 100 test engines (11 > cap 125). 15 sensors kept (6 dropped: `s1, s5, s10, s16, s18, s19`), 90 features. CV tolerance $\tau = 1.658$. Predeclared winner: `random_forest` (val-cut 15.180 vs XGBoost 13.537). Lowest test RMSE: `xgboost` (13.015 vs RF 14.447 vs Ridge 15.516).
- **FD002 (Phase 1 Confirmatory baseline; test set viewed twice after Part 3 v2):** 259 test engines (57 > cap 125). 17 sensors kept (4 dropped: `s1, s5, s18, s19`), 102 features. CV tolerance $\tau = 1.284$. Predeclared winner: `ridge` (val-cut 17.518 vs XGBoost 16.984; Ridge is simpler). Lowest test RMSE: `xgboost` (13.492 vs RF 14.452 vs Ridge 16.123).
- **FD003 (Exploratory):** 100 test engines (15 > cap 125). 16 sensors kept (5 dropped: `s1, s5, s16, s18, s19`), 96 features. CV tolerance $\tau = 1.416$. Predeclared winner: `random_forest` (val-cut 14.844 vs XGBoost 13.996). Lowest test RMSE: `xgboost` (13.448 vs RF 14.357 vs Ridge 16.207). Note: on FD003, XGBoost has lower test RMSE but a worse test NASA score (5.668) than Random Forest (4.684).
- **FD004 (Phase 1 Confirmatory baseline; test set viewed twice after Part 3 v2):** 248 test engines (67 > cap 125). 17 sensors kept (4 dropped: `s1, s5, s18, s19`), 102 features. CV tolerance $\tau = 0.985$. Predeclared winner: `random_forest` (val-cut 17.218 vs XGBoost 16.432). Lowest test RMSE: `xgboost` (15.240 vs RF 15.498 vs Ridge 18.944).

### Detailed Metrics (Protocol A: Primary Capped; Protocol B: Uncapped Diagnostic)

#### FD001 (Single condition, single fault mode — EXPLORATORY)
| Model | Val-Cut RMSE | CV-OOF RMSE | Test A MAE | Test A RMSE | Test A R² | NASA mean A | Test B MAE | Test B RMSE | Test B R² | NASA mean B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_mean | 42.328 | 41.383 | 34.830 | 41.942 | -0.095 | 333.545 | 35.900 | 43.067 | -0.074 | 336.292 |
| ridge | 17.198 | 16.527 | 12.721 | 15.516 | 0.850 | 3.882 | 13.791 | 16.951 | 0.834 | 4.456 |
| random_forest (winner) | 15.180 | 17.111 | 10.664 | 14.447 | 0.870 | 3.676 | 11.734 | 15.539 | 0.860 | 3.994 |
| xgboost | 13.537 | 15.075 | 9.579 | 13.015 | 0.895 | 2.815 | 10.649 | 14.199 | 0.883 | 3.125 |

#### FD002 (6 operating conditions, single fault mode — Phase 1 CONFIRMATORY baseline; test set viewed twice after Part 3 v2)
| Model | Val-Cut RMSE | CV-OOF RMSE | Test A MAE | Test A RMSE | Test A R² | NASA mean A | Test B MAE | Test B RMSE | Test B R² | NASA mean B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_mean | 41.523 | 41.946 | 38.142 | 44.929 | -0.095 | 446.293 | 45.636 | 54.083 | -0.011 | 591.619 |
| ridge (winner) | 17.518 | 18.880 | 12.972 | 16.123 | 0.859 | 4.375 | 20.466 | 28.849 | 0.712 | 42.290 |
| random_forest | 18.493 | 18.914 | 10.173 | 14.452 | 0.887 | 3.965 | 17.667 | 27.272 | 0.743 | 39.786 |
| xgboost | 16.984 | 17.593 | 9.739 | 13.492 | 0.901 | 3.059 | 17.234 | 26.428 | 0.759 | 29.696 |

#### FD003 (Single condition, 2 fault modes — EXPLORATORY)
| Model | Val-Cut RMSE | CV-OOF RMSE | Test A MAE | Test A RMSE | Test A R² | NASA mean A | Test B MAE | Test B RMSE | Test B R² | NASA mean B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_mean | 42.436 | 40.992 | 36.443 | 43.700 | -0.245 | 576.869 | 38.003 | 45.070 | -0.185 | 579.496 |
| ridge | 16.482 | 17.302 | 13.144 | 16.207 | 0.829 | 4.904 | 14.704 | 17.990 | 0.811 | 5.692 |
| random_forest (winner) | 14.844 | 15.877 | 10.464 | 14.357 | 0.866 | 4.684 | 12.024 | 16.175 | 0.847 | 5.310 |
| xgboost | 13.996 | 14.989 | 9.335 | 13.448 | 0.882 | 5.668 | 10.895 | 15.048 | 0.868 | 6.115 |

#### FD004 (6 operating conditions, 2 fault modes — Phase 1 CONFIRMATORY baseline; test set viewed twice after Part 3 v2)
| Model | Val-Cut RMSE | CV-OOF RMSE | Test A MAE | Test A RMSE | Test A R² | NASA mean A | Test B MAE | Test B RMSE | Test B R² | NASA mean B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_mean | 42.943 | 40.996 | 38.059 | 45.565 | -0.124 | 664.035 | 46.753 | 54.902 | -0.014 | 764.850 |
| ridge | 18.396 | 19.634 | 14.796 | 18.944 | 0.806 | 7.920 | 23.489 | 30.614 | 0.685 | 30.258 |
| random_forest (winner) | 17.218 | 17.702 | 10.867 | 15.498 | 0.870 | 5.560 | 19.560 | 27.463 | 0.746 | 21.094 |
| xgboost | 16.432 | 16.536 | 10.614 | 15.240 | 0.874 | 5.117 | 19.308 | 27.137 | 0.752 | 19.939 |

See `reports/extra/results_all_subsets.csv` and `reports/extra/results_all_subsets.md` for full machine-readable tables. Test scores above were not used for model selection. Detailed prediction files and generated outputs are local and excluded from the submission ZIP.

### Model Improvement v2 (Controlled Ablations & Exploratory Evaluation)

Under Rule R9, improvements were developed using validation-cut and CV out-of-fold metrics only on training engines, frozen into `config_v2.yaml` (committing before test scoring), and evaluated once per subset for `v2` via `src/evaluate.py` (which constituted a second viewing of the FD002 and FD004 test sets after Phase 1). **Baseline `v1` (`config.yaml`, window 30) remains the predeclared deliverable and active dashboard model; `v2` (`config_v2.yaml`, window 40) is an exploratory train-side follow-up (not rejected because of test results).** All `v2` test scores are strictly **EXPLORATORY**.

#### Controlled Ablations Summary (FD001 Training Data)
1. **RUL Cap Ablation (`cap: 100, 125, 150`)**:
   - `cap=100`: Val Protocol B RMSE = 29.04, CV Protocol B = 45.22, Near-Failure ($RUL \le 30$) MAE = 3.20 (Val) / 4.23 (CV). Penalizes true long-range RUL severely (+7.35 cycles).
   - `cap=125`: Val Protocol B RMSE = 22.35, CV Protocol B = 37.87, Near-Failure MAE = 3.03 (Val) / 4.39 (CV). Optimal balance point.
   - `cap=150`: Val Protocol B RMSE = 21.39, CV Protocol B = 34.74, Near-Failure MAE = 3.46 (Val) / 4.78 (CV). Worse near-failure resolution.
   - *Decision:* Retain `rul_cap: 125`.
2. **Window Size Ablation (`window: 20, 30, 40, 50`)**:
   - Window 20: CV-cut RMSE = 17.13 ± 1.85, Val-cut = 16.97.
   - Window 30 (Baseline): CV-cut RMSE = 14.99 ± 1.78, Val-cut = 13.54.
   - Window 40: CV-cut RMSE = 13.58 ± 1.57 (-1.41 cycles vs baseline; beats CV noise), Val-cut = 11.88, Near MAE = 3.02.
   - Replicated on validation cuts across other subsets: FD002 (-1.92 cycles), FD003 (-1.95 cycles), FD004 (-0.95 cycles).
   - *Decision:* Upgrade to `window_size: 40` in `config_v2.yaml`.
3. **Feature Set Ablation (`v1` vs `v2`)**:
   - Replacing `v1` features with the `v2` feature set (dropping `slope` and adding `diff`, `ewma`, and `last_minus_mean`) degraded Random Forest CV-cut RMSE from 17.04 to 21.40 (+4.36 cycles WORSE) and XGBoost from 14.99 to 19.30 (+4.31 cycles WORSE); the combined change hurt, and the cause was not isolated.
   - *Decision:* Retain robust 90-feature `v1` set; reject `v2` feature set.
4. **Hyperparameter Tuning & Deep Architectures**:
   - Randomized grid tuning (20 iterations) yielded marginal CV gains within fold noise ($\Delta \le \sigma_{\text{CV}}$: RF -0.05, XGBoost -0.33); default hyperparameters retained.
   - Deep 1D-CNN (Val-cut RMSE = 13.81) and LSTM (Val-cut RMSE = 14.35) did not outperform gradient boosted trees (13.54).

#### Official Test Set Comparison: Baseline (v1) vs Upgraded (v2)
Evaluated on the exact same test engines under Protocol A (capped at 125) and Protocol B:

| Subset | Model | v1 ProtA RMSE | v2 ProtA RMSE | Diff ProtA | v1 ProtB RMSE | v2 ProtB RMSE | Diff ProtB | v1 NASA | v2 NASA | Diff NASA |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FD001 | ridge | 15.52 | 14.89 | **-0.62** | 16.95 | 16.36 | **-0.60** | 3.88 | 3.52 | **-0.36** |
| FD001 | random_forest | 14.45 | 12.37 | **-2.07** | 15.54 | 13.43 | **-2.11** | 3.68 | 2.73 | **-0.94** |
| FD001 | xgboost | 13.02 | 13.36 | +0.35 | 14.20 | 14.38 | +0.18 | 2.82 | 3.29 | +0.47 |
| FD002 | ridge | 16.12 | 15.40 | **-0.72** | 28.85 | 27.90 | **-0.95** | 4.38 | 3.98 | **-0.40** |
| FD002 | random_forest | 14.45 | 13.40 | **-1.05** | 27.27 | 25.30 | **-1.98** | 3.96 | 3.42 | **-0.55** |
| FD002 | xgboost | 13.49 | 12.66 | **-0.83** | 26.43 | 24.80 | **-1.63** | 3.06 | 2.89 | **-0.17** |
| FD003 | ridge | 16.21 | 15.35 | **-0.86** | 17.99 | 17.41 | **-0.58** | 4.90 | 4.33 | **-0.58** |
| FD003 | random_forest | 14.36 | 13.69 | **-0.67** | 16.17 | 15.30 | **-0.88** | 4.68 | 4.36 | **-0.33** |
| FD003 | xgboost | 13.45 | 12.86 | **-0.59** | 15.05 | 14.30 | **-0.75** | 5.67 | 4.37 | **-1.30** |
| FD004 | ridge | 18.94 | 17.99 | **-0.95** | 30.61 | 29.85 | **-0.76** | 7.92 | 6.43 | **-1.49** |
| FD004 | random_forest | 15.50 | 14.59 | **-0.91** | 27.46 | 26.95 | **-0.51** | 5.56 | 4.54 | **-1.02** |
| FD004 | xgboost | 15.24 | 14.55 | **-0.69** | 27.14 | 26.91 | **-0.22** | 5.12 | 4.28 | **-0.84** |

*Summary:* 11 of 12 evaluations showed systematic improvement across all four subsets; 1 regression (FD001 XGBoost +0.35 RMSE, well within seed standard error of $\pm 0.44$) is openly reported. Full details in `reports/extra/v2/v1_vs_v2_comparison.md`.

### Trust, Explainability & Cross-Subset Diagnostics (Part 4)

- **Split-Conformal Prediction Intervals (`src/uncertainty.py`, `reports/extra/uncertainty_coverage_study.md`)**:
  - Calibrated strictly from CV out-of-fold residuals (`oof_cut`) for 80% and 90% confidence targets, clipped to $[0, 125]$, and covering **capped RUL only (cap 125)**.
  - Under Protocol A (capped truth), empirical 80%/90% coverage on saved official test predictions reaches 85%/92% (FD001 RF), 88.4%/94.6% (FD002 Ridge), 80.0%/96.0% (FD003 RF), and 86.3%/93.5% (FD004 RF).
  - **Honest Coverage Failures (Rule R5):** Coverage falls to **0.0%** across all subsets and models for engines with uncapped true RUL $> 125$ cycles because intervals are clipped at the cap, and uncapped Protocol B 90% coverage drops to 67.3–75.3% on multi-condition subsets (FD002/FD004).
- **Sensor Explainability & Seed Stability (`scripts/explainability_study.py`, `docs/EXPLAINABILITY_NOTE.md`)**:
  - Validation sensor-group permutation importance across all 4 subsets and 5 random seeds (42, 101, 2024, 7, 999) identifies `sensor_11` (`Ps30`, static pressure at HPC outlet) as rank #1 across every subset (`top5_freq = 1.0`), followed by `sensor_4` (`T50`), `sensor_9` (`Nc`), `sensor_12` (`phi`), `sensor_14` (`NRc`), and in multi-fault FD004 `sensor_13` (`NRf`) — directly matching the HPC degradation and EGT/stall-margin physics described in Saxena et al. (PHM08 Table 2 & Section VI.C.4).
- **Cross-Subset Error Analysis (`src/error_analysis.py`, `reports/extra/cross_subset_complexity_matrix.md`)**:
  - Extended all diagnostics (RUL bins, near-failure $\le 30$ with explicit denominators, FD001 Protocol A late-prediction shares of 66% for Random Forest and 66% for XGBoost vs 58% for Ridge from `error_analysis_FD001_*_test.csv`, worst-10 engines, and Cluster 0–5 breakdowns on FD002/FD004 validation & CV splits) across FD001–FD004.
  - Point Protocol A XGBoost test RMSE differences across subsets are +0.47 cycles (FD001 13.02 $\to$ FD002 13.49), +0.43 cycles (FD001 $\to$ FD003 13.45), and +2.22 cycles (FD001 $\to$ FD004 15.24), but their 95% bootstrap confidence intervals overlap heavily ([10.85, 15.19], [11.99, 15.02], [10.67, 16.44], [13.29, 17.33] in `reports/extra/bootstrap_test_metrics.csv`), so these Protocol A point differences are not statistically separated.
- **Dashboard Trust & Transparency (`app/streamlit_app.py`)**:
  - Added prominent simulated-data / turbofan-proxy disclaimer and per-subset Confirmatory vs Exploratory status banner, dual model-selection transparency card (Predeclared vs Lowest-Test-RMSE), 80%/90% conformal interval bands with coverage caveats, and interactive validation explainability panels.

## Limitations
- Simulated data; a turbofan proxy for a possibly different engine type.
- The RUL cap hides true long-range RUL: a model can never predict above it.
- The test truncation distribution is not documented in the sources reviewed, so the simulated cuts used for
  validation are an assumption. The RUL-file-to-engine pairing is a community convention.
- Verified on Windows/Python 3.13.1 with versions recorded in `docs/audit/FINAL_AUDIT_REPORT.md`; other operating systems and
  versions are unverified.
- The dashboard expects the 26-column format and was tested headless, not in a browser.

## Citation
NASA's [C-MAPSS simulated data page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) lists the
FD001–FD004 files and cites A. Saxena, K. Goebel, D. Simon, and N. Eklund, “Damage Propagation Modeling for Aircraft
Engine Run-to-Failure Simulation,” PHM08 (2008). NASA DASHlink also provides the dataset citation and notes that
the licence is unspecified; see `DATASET_SETUP.md` before redistributing source data.
