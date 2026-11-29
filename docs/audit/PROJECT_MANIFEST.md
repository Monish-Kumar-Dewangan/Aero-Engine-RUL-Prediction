# Project Manifest & Architecture Inventory

> **Document Status:** Active repository and archive manifest. Clearly separates **shipped compact-archive files** from **generated locally when you run the pipeline**.

This manifest provides a comprehensive catalog of all active repository files, operational assets, visual artifacts, and test suites in the `Aero_Engine_RUL_Prediction` workspace.

---

## 1. Source Code & Script Components (65 Core Python Files)

> [!NOTE]
> **Audit Note on Python File Count Reconciliation**:
> The repository contains **65 real, core Python files** across `src/` (16), `scripts/` (17), `app/` (1), and `tests/` (31). Scratch and prompt artifacts were archived outside the workspace prior to submission.

### Core Machine Learning Modules (`src/` — 16 files)
| File | Lines | Purpose |
|:---|:---:|:---|
| `src/__init__.py` | 0 | Package initialization marker for `src`. |
| `src/config.py` | 150 | Strongly-typed configuration parser, path resolver, and seed definitions. |
| `src/data_loader.py` | 162 | C-MAPSS raw space-delimited data ingestion, piecewise RUL target formulation, engine-level splits. |
| `src/preprocessing.py` | 150 | Preprocessor pipeline: K-Means regime clustering, per-cluster z-scoring, invariant sensor dropping ($\sigma \le 10^{-6}$). |
| `src/features.py` | 170 | Causal sliding-window feature extraction ($W=30$ default, $W=40$ v2), edge padding, temporal statistics (v1: 6 stats; v2: 8 stats). |
| `src/metrics.py` | 76 | Regression metrics (MAE, RMSE, $R^2$) and asymmetric NASA scoring function ($e^{d/10}-1$ vs $e^{-d/13}-1$). |
| `src/models.py` | 79 | Model factory for Ridge (scaled pipeline), Random Forest (`n_jobs=-1`), XGBoost (`best_iteration+1`), and Dummy Mean reference. |
| `src/deep_models.py` | 277 | PyTorch 1D-CNN and LSTM architectures with safe lazy import fallbacks (`torch` optional). |
| `src/selection.py` | 166 | Predeclared model selection (Rule v1) based on CV tolerance heuristic ($\tau$) and parsimony hierarchy. |
| `src/selection_v2.py` | 225 | Post-hoc exploratory model selection (Rule v2) using CV-cut RMSE mean and 1-SE parsimony rule. |
| `src/uncertainty.py` | 96 | Split-conformal prediction intervals (80% & 90%, clipped to $[0, \text{cap}]$) calibrated from CV OOF residuals only. |
| `src/train.py` | 341 | 5-Fold GroupKFold CV trainer, preprocessor serialization, model training orchestration. |
| `src/evaluate.py` | 186 | Protocol A (capped) & Protocol B (uncapped) official test evaluation and comparisons. |
| `src/error_analysis.py` | 428 | Residual analysis across all 4 subsets, RUL bins, near-failure denominators, cluster breakdown (FD002/FD004), factorial matrix. |
| `src/visualize.py` | 385 | Publication-grade Matplotlib figures: EDA distributions, predicted vs true scatters, residuals, trajectories. |
| `src/predict.py` | 359 | Production inference interface with CSV schema validation, conformal intervals wrapper, and sensor attribution loading. |

### Utility & Execution Scripts (`scripts/` — 17 files)
| File | Lines | Purpose |
|:---|:---:|:---|
| `scripts/build_results_table.py` | 279 | Extracts metrics and run metadata across all subsets into consolidated CSV and Markdown tables. |
| `scripts/build_zip.py` | ~175 | Deterministic project packager shipping code, configs (`v1`/`v2`), tests, docs, small tables/screenshots, synthetic samples, and small `.joblib` models (excluding `data/raw` and large `random_forest.joblib`). |
| `scripts/check_data.py` | 111 | Dataset validator checking dimensions, NaNs, monotonicity, and engine ID ranges. |
| `scripts/label_shuffle_check.py` | 125 | Target-scrambling permutation sanity check verifying predictive signal over shuffled labels. |
| `scripts/make_samples.py` | 217 | Generates synthetic engine operational sequences and sample manifests for dashboard demos. |
| `scripts/run_pipeline.py` | 112 | End-to-end automation runner executing data checks, training, evaluation, analysis, and visualization. |
| `scripts/seed_study.py` | 583 | Multi-seed iteration (5 seeds across all 4 subsets), paired bootstrap (2,000 resamples), and metric bootstrap. |
| `scripts/selection_rule_audit.py` | 217 | Comprehensive audit reproducing selection decisions, tolerance bands, and validation-cut cluster bootstrap CIs. |
| `scripts/history_length_study.py` | 170 | Analysis and visualization of prediction error and late-prediction bias vs observed history length. |
| `scripts/capture_screenshots.py` | 145 | Chrome DevTools Protocol automation capturing dual-viewport screenshots of all 8 dashboard pages + interactive views. |
| `scripts/ablation_study.py` | 275 | Controlled ablation study on RUL cap (100, 125, 150), window size (20, 30, 40, 50), and feature sets (v1 vs v2). |
| `scripts/hyperparameter_study.py` | 150 | Hyperparameter tuning exploration (n_iter 20, validation-cut RMSE) for Random Forest and XGBoost. |
| `scripts/late_prediction_study.py` | 160 | Late-prediction mitigation study evaluating asymmetric loss weighting and CV out-of-fold bias correction shifts. |
| `scripts/deep_models_study.py` | 145 | Deep neural model benchmarking (1D-CNN, LSTM) under identical causal window protocol. |
| `scripts/evaluate_v2.py` | 146 | Model improvement v2 training, official test evaluation, audit logging, and v1-vs-v2 comparison generation. |
| `scripts/uncertainty_study.py` | 109 | Empirical conformal interval coverage and width evaluation across all 4 subsets and failure slices. |
| `scripts/explainability_study.py` | 289 | Sensor-group permutation importance on validation splits, 5-seed ranking stability, and PHM08 physical trace. |

### Dashboard Application (`app/` — 1 file)
| File | Lines | Purpose |
|:---|:---:|:---|
| `app/streamlit_app.py` | ~1950 | Unified, single-file research dashboard with 8 native sidebar sections, integrity/status banner, dual-selection transparency card, conformal interval bands, explainability panel, and cluster diagnostics. |

### Test Suites & Test Harness (`tests/` — 31 files)
| File | Lines | Purpose |
|:---|:---:|:---|
| `tests/conftest.py` | 134 | Shared pytest fixtures: mock C-MAPSS datasets, temporary directories, configuration overrides. |
| `tests/test_ablation_study.py` | ~25 | Unit tests for controlled ablation evaluation runner and metrics formatting. |
| `tests/test_app.py` | ~290 | AppTest and headless navigation test suite for `app/streamlit_app.py` covering all 8 pages, banners, intervals, and dual selection. |
| `tests/test_build_results_table.py` | ~52 | Unit tests for four-subset results table extraction, formatting, and CLI runner. |
| `tests/test_check_data.py` | 124 | Tests for data validation script. |
| `tests/test_config.py` | 155 | Tests for configuration loader and schema validation. |
| `tests/test_dashboard_data.py` | ~250 | Unit test suite for `app/streamlit_app.py` data access, formatting, and chart helper functions. |
| `tests/test_data_loader.py` | 203 | Tests for C-MAPSS loader, piecewise RUL target calculation, and engine-level splitting. |
| `tests/test_deep_models.py` | ~45 | Tests for 1D-CNN and LSTM architectures, training loop, and loss convergence. |
| `tests/test_error_analysis.py` | 239 | Tests for residual computation, binning logic, near-failure denominators, cluster errors, and complexity matrix. |
| `tests/test_evaluate.py` | 255 | Tests for Protocol A and Protocol B calculations and report generation. |
| `tests/test_evaluate_v2.py` | ~25 | Unit tests for v2 evaluation harness, logging, and metrics aggregation. |
| `tests/test_explainability.py` | 64 | Tests for group permutation importance calculation, PNG plotting, and anti-leakage verification. |
| `tests/test_features.py` | 320 | Tests for causal rolling window statistics, v1 vs v2 features, edge padding, causality, and simulated truncation. |
| `tests/test_history_length_study.py` | ~45 | Tests for history length error curves and temporal causal isolation. |
| `tests/test_hyperparameter_study.py` | ~25 | Tests for hyperparameter search space and validation-cut tuning runner. |
| `tests/test_label_shuffle_check.py` | 72 | Tests for permutation test harness. |
| `tests/test_late_prediction_study.py` | ~30 | Tests for asymmetric loss objective, bias correction shift, and safety metrics. |
| `tests/test_make_samples.py` | 408 | Tests for synthetic sample generation, CSV formatting, and JSON manifests. |
| `tests/test_metrics.py` | 142 | Tests for MAE, RMSE, $R^2$, and hand-calculated asymmetric NASA scoring values. |
| `tests/test_models.py` | 196 | Tests for model initialization, training fit, and prediction API compatibility. |
| `tests/test_multicondition_subsets.py` | ~102 | Tests for multi-condition subsets (FD001–FD004) artifacts, sensor filtering, and selection. |
| `tests/test_no_leakage.py` | 486 | Mathematical anti-leakage tests verifying disjoint engines, causal windows, and isolation. |
| `tests/test_predict.py` | 369 | Tests for real-time inference, column reordering, missing column rejection, and short sequence padding. |
| `tests/test_run_pipeline.py` | 180 | Tests for pipeline automation runner. |
| `tests/test_seed_study.py` | ~200 | Tests for multi-seed iteration, bootstrap calculations, and preprocessor training data isolation. |
| `tests/test_selection.py` | 247 | Tests for predeclared CV tolerance rule and parsimony tie-breaking hierarchy. |
| `tests/test_selection_rule_audit.py` | 44 | Unit tests for selection rule audit reproduction and validation cut cluster bootstrap. |
| `tests/test_selection_v2.py` | 78 | Unit tests for Selection Rule v2 ranking, 1-SE tolerance, and production comparison. |
| `tests/test_uncertainty.py` | 110 | Tests for split-conformal quantiles, synthetic exchangeable target coverage, and clipping bounds. |
| `tests/test_visualize.py` | 311 | Tests for plotting routines and Matplotlib figure outputs. |

---

## 2. Configuration, Data & Visual Artifacts

### Configuration & Launcher Files (6 files)
- `config.yaml` (116 lines): Master hyperparameters, feature lists, model grids, and threshold settings (`v1` predeclared deliverable).
- `config_v2.yaml`: Exploratory `v2` configuration (`window_size: 40`, train-side follow-up).
- `pytest.ini` (4 lines): Pytest discovery flags and filter warnings.
- `.streamlit/config.toml`: Dark theme and usage-stats opt-out configuration.
- `run_dashboard.bat`: Windows batch launcher (`cd /d "%~dp0"` + `.venv` detection).
- `requirements.txt` (16 lines): Pinned verified Windows runtime dependencies.
- `requirements.lock.txt` (55 lines): Prior Ubuntu Linux dependency freeze (kept for reference).

### Academic Documentation & Audit Files (`docs/` & `docs/audit/` — 13 files, Shipped)
- `README.md`: Primary project documentation, architecture, and quickstart.
- `DATASET_SETUP.md`: Guide for NASA C-MAPSS acquisition and verification (12 files across 4 subsets).
- `docs/README.md`: Index of all documentation and audit files in `docs/` and `docs/audit/`.
- `docs/audit/PROJECT_MANIFEST.md`: Manifest separating shipped files from locally generated pipeline artifacts.
- `docs/audit/FINAL_AUDIT_V2.md`: **Current** post-Part-5 audit scoring 8 rubric areas and listing 5 non-code blockers.
- `docs/audit/FINAL_AUDIT_REPORT.md`: Historical milestone audit report and addenda.
- `docs/audit/SUBMISSION_READINESS_REPORT.md`: Historical academic submission readiness evaluation.
- `docs/VIVA_GUIDE.md`: Examiner viva defense questions (Q1–Q24) and structured answers.
- `docs/SELECTION_RULE_NOTE.md`: Plain-language technical note on Selection Rule v1 audit and v2 alternative.
- `docs/EXPLAINABILITY_NOTE.md`: Plain-language sensor explainability, seed ranking stability, and PHM08 physical trace.
- `docs/REPORT_OUTLINE.md`: Structured academic report outline (moved from `report/REPORT_TEMPLATE.md`).
- `docs/IMPROVEMENT_RULES.md`: Non-negotiable working rules R1–R9.
- `docs/IMPROVEMENT_LOG.md`: Append-only progress log.
- `reports/test_view_log.md`: Confirmatory test evaluation audit log.

### Master Results, Trust & Audit Artifacts (`reports/extra/`)
- `reports/extra/results_all_subsets.csv` & `.md`: Consolidated 16-row master results across all 4 subsets.
- `reports/extra/seed_study_FD001..FD004.csv`: 5-seed stability studies across all 4 subsets.
- `reports/extra/paired_bootstrap_all.csv` & `bootstrap_test_metrics.csv`: 2,000 engine resamples bootstrap CIs.
- `reports/extra/selection_rule_audit.csv` & `validation_pool_bootstrap.csv`: Selection rule audit and cluster bootstrap CIs.
- `reports/extra/uncertainty_coverage_study.csv` & `.md`: Split-conformal empirical coverage & failure slice audit (80% & 90%).
- `reports/extra/permutation_importance_<subset>_<model>.csv`: Validation sensor-group permutation importance tables.
- `reports/extra/sensor_importance_stability.csv` & `sensor_importance_summary.csv`: Top sensor ranking stability across 5 seeds.
- `reports/extra/explainability_report.md`: Explainability synthesis traced strictly to PHM08 paper.
- `reports/extra/cross_subset_complexity_matrix.csv` & `.md`: 2x2 factorial complexity table (Single/Multi-Condition vs Single/Multi-Fault).
- `reports/extra/figures/permutation_importance_*.png`: Sensor group permutation importance bar plots per subset.

## 3. Shipped vs Locally Generated Pipeline Assets

### Shipped in Compact Archive (`scripts/build_zip.py`)
- All 65 Python files (`src/`, `scripts/`, `app/streamlit_app.py`, `tests/`)
- Configuration & launchers (`config.yaml`, `config_v2.yaml`, `pytest.ini`, `.gitignore`, `.streamlit/config.toml`, `run_dashboard.bat`, `requirements.txt`, `requirements.lock.txt`)
- All documentation in `README.md`, `DATASET_SETUP.md`, `docs/`, `docs/audit/`, and `reports/test_view_log.md`
- Small pre-trained baseline models (`dummy_mean.joblib`, `ridge.joblib`, `xgboost.joblib` across `FD001`–`FD004` = 12 files)
- Small evaluation tables & JSON summaries in `reports/metrics/` (omitting multi-MB `oof_window_*` and `val_window_*` CSVs) and all `reports/extra/` tables & `.md` reports
- Synthetic bundled demo samples (`app/sample_data/*`, 10 files)
- **Visual Assets (< 400 KB) Shipped in Archive:**
  - 20 Headless Chrome Browser Screenshots (`reports/figures/screenshots/*.png`): `01_overview_{1366x768,1920x1080}`, `02_predict_rul_{1366x768,1920x1080}`, `02b_predict_rul_result_1920x1080`, `02c_predict_rul_intervals_scrolled`, `03_dataset_explorer_{1366x768,1920x1080}`, `04_eda_{1366x768,1920x1080}`, `05_preprocessing_features_{1366x768,1920x1080}`, `06_model_performance_{1366x768,1920x1080}`, `06b_explainability_coverage_1920x1080`, `07_prediction_diagnostics_{1366x768,1920x1080}`, `08_methodology_limitations_{1366x768,1920x1080}`, `sidebar_current`
  - 8 Explainability Bar Plots (`reports/extra/figures/permutation_importance_*.png`)
  - 20 `< 400 KB` FD001 Figures (`reports/figures/`): `engine_lengths_FD001.png`, `rul_cap_example_FD001.png`, `sensor_rul_correlation_FD001.png`, `model_comparison_FD001.png`, `pred_vs_true_FD001_{dummy_mean, ridge, random_forest, xgboost}.png` (4), `residuals_FD001_{dummy_mean, ridge, random_forest, xgboost}.png` (4), `error_by_rul_bin_FD001_{dummy_mean, ridge, random_forest, xgboost}.png` (4), `trajectories_FD001_{dummy_mean, ridge, random_forest, xgboost}.png` (4)

### Downloaded Separately or Generated Locally When You Run the Pipeline (NOT in Compact Archive)
- **Raw NASA C-MAPSS Data (`data/raw/` — download separately per `DATASET_SETUP.md`, 12 `.txt` files = 265,963 lines total):**
  - Operational train/test records (8 files): `train_FD001.txt` (20,631), `test_FD001.txt` (13,096), `train_FD002.txt` (53,759), `test_FD002.txt` (33,991), `train_FD003.txt` (24,720), `test_FD003.txt` (16,596), `train_FD004.txt` (61,249), `test_FD004.txt` (41,214) = **265,256** rows.
  - Ground truth RUL vectors (4 files): `RUL_FD001.txt` (100), `RUL_FD002.txt` (259), `RUL_FD003.txt` (100), `RUL_FD004.txt` (248) = **707** rows.
- **Large Trained Models (generated by `python scripts/run_pipeline.py`):**
  - `models/FD001..4/random_forest.joblib` (~225.6 MB total across 4 subsets) and exploratory `models_v2/*`
- **Large Window Prediction CSVs (generated by `python scripts/run_pipeline.py`):**
  - `reports/metrics/oof_window_*` and `reports/metrics/val_window_*`
- **`>= 400 KB` & Multi-Subset Figures (generated by `python scripts/run_pipeline.py` / `python scripts/history_length_study.py`):**
  - `reports/figures/sensor_trends_FD001.png` (417.9 KB), `reports/figures/history_length_error_FD001.png` (509.8 KB), `reports/figures/history_length_error_FD003.png` (412.6 KB), and all `FD002`–`FD004` chart PNGs in `reports/figures/`.
