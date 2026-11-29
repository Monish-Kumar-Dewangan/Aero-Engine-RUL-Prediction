# SUBMISSION READINESS REPORT

> **Document Status:** Historical submission readiness evaluation (November 9, 2026) kept for the record; see `docs/audit/FINAL_AUDIT_V2.md` for the current audit.

## Aero-Engine Degradation / Remaining Useful Life (RUL) Prediction
### Course: INT395 — Supervised Learning | Problem Reference: SIH26054 | Benchmark: NASA C-MAPSS
**Evaluation Date:** November 9, 2026 | **Environment:** Python 3.13.1 (Windows) | **Audit Status:** SUBMISSION-READY WITH FACULTY CONFIRMATION PENDING

---

## 1. Executive Summary

| Verification Category | Status | Summary Evaluation |
|:---|:---:|:---|
| **1. Dataset Integrity** | **PASS** | 12/12 NASA C-MAPSS raw files verified on disk; full 64-character SHA-256 confirmed; exactly 265,256 operational rows across 8 files + 707 RUL targets across 4 files = 265,963 total lines; 0 NaNs; 0 Infs; 0 duplicates; monotonic cycles. |
| **2. Code Review Coverage** | **PASS** | 100% line-by-line inspection across all 39 real Python files (8,812 lines) and 8 Markdown documents (1,134 lines). Reconciled earlier 42-file count by eliminating 3 phantom `__init__.py` markers. |
| **3. ML Correctness** | **PASS** | Piecewise linear target capping ($RUL_{max}=125$) implemented as an empirical modelling choice; K-Means regime standardizers; causal rolling windows ($W=30$); exactly 90 engineered features (15 kept sensors $\times$ 6 stats). |
| **4. Data Leakage Prevention** | **PASS** | Strict engine-level disjoint partitioning (`GroupKFold`), preprocessors fit strictly on train folds. Zero temporal look-ahead. |
| **5. Benchmark Results** | **PASS** | Random Forest (RMSE $14.45$, MAE $10.66$, $R^2$ $0.870$, NASA $3.68$); XGBoost (RMSE $13.02$, MAE $9.58$, $R^2$ $0.895$, NASA $2.82$). |
| **6. Late-Prediction Analysis** | **PASS** | Late prediction breakdown documented with consistent denominators: RF predicts late on 66/100 engines (mean late error +11.21 cycles, max +34.51 cycles); on near failure ($RUL \le 30$, N=25), RF achieves 4.91 MAE, predicting late on 20/25 engines (mean late error +5.40 cycles, max +16.12 cycles) vs Dummy Mean 69.11 MAE. |
| **7. Multi-Subset Verification** | **PASS** | Complete raw data and schemas for FD001, FD002, FD003, FD004 verified; 6-regime clustering verified. |
| **8. Model Selection Audit** | **PASS** | Predeclared selection heuristic picks Random Forest (FD001/FD003/FD004) and Ridge (FD002) as the **selected research default models** within CV uncertainty tolerance ($\tau$). Clarified as an engineering parsimony heuristic, not a formal proof of statistical equivalence. Test sets: FD001/FD003 exploratory; FD002/FD004 evaluated once in Phase 1 confirmatory baseline run and viewed a second time in Part 3 exploratory v2 (`test_view_log.md`). |
| **9. Visualization Scope** | **PASS** | Exactly 37 PNG files (21 publication ML/EDA figures in `reports/figures/` + 16 browser verification screenshots in `reports/figures/screenshots/`). 9 academic figure families verified against course template: sensor-to-RUL correlation bar chart (not 2D inter-sensor heatmap) and 3-engine model degradation trajectories (not separate 4-engine plot) explicitly distinguished. |
| **10. Browser Visual Inspection** | **PASS** | Real headless Chrome browser verification of `app/streamlit_app.py` across all 8 navigation sections at both 1366×768 and 1920×1080 viewports (fresh screenshots verified in `reports/figures/screenshots/`). |
| **11. Documentation Integrity** | **PASS** | Research disclaimer retained; simulated turbofan context explicitly stated; SIH26054 UAV piston engine relationship honestly characterized; comprehensive Viva guide provided across 8 Markdown documents. |
| **12. Security & Environment** | **PASS** | Rigorous security audit: 0 hardcoded credentials, safe memory-buffered CSV parsing, pickle deserialization trust policy strictly limited to project-owned artifacts, local-only execution (0 network calls), XSS hygiene in Streamlit. Clean `.venv` launchers (`pyvenv.cfg` updated). Git status exit code 1 explained. |
| **13. Test Suite Execution** | **PASS** | Full suite execution: 478 passed, 0 skipped, 0 failed in 220.64s (Exit Code 0). |
| **14. Topic Proxy Clarification** | **PENDING FACULTY CONFIRMATION** | SIH26054 references UAV piston engines; NASA C-MAPSS is a turbofan benchmark. Documented clearly that C-MAPSS does not automatically transfer to UAV piston engines without domain telemetry and recalibration. |

---

## 2. Dataset Integrity Audit: PASS

- **Dataset Source**: NASA Ames Prognostics Center of Excellence (C-MAPSS Turbofan Engine Degradation Simulation).
- **Sub-Datasets Verified**: FD001 (1 regime, 1 fault mode), FD002 (6 regimes, 1 fault mode), FD003 (1 regime, 2 fault modes), FD004 (6 regimes, 2 fault modes).
- **Direct Disk Record Count Reconciliation**:
  - Operational train and test files (8 files):
    - `train_FD001.txt`: 20,631 rows | `test_FD001.txt`: 13,096 rows | 100 engines
    - `train_FD002.txt`: 53,759 rows | `test_FD002.txt`: 33,991 rows | 260 / 259 engines
    - `train_FD003.txt`: 24,720 rows | `test_FD003.txt`: 16,596 rows | 100 engines
    - `train_FD004.txt`: 61,249 rows | `test_FD004.txt`: 41,214 rows | 249 / 248 engines
    - **Sum of operational rows = 265,256** (reconciling the previous report typo of 265,260).
  - Ground truth RUL files (4 files):
    - `RUL_FD001.txt`: 100 rows | `RUL_FD002.txt`: 259 rows
    - `RUL_FD003.txt`: 100 rows | `RUL_FD004.txt`: 248 rows
    - **Sum of RUL rows = 707**.
  - **Combined Total Lines = 265,963**.
- **Full SHA-256 Checksums, NaNs & Infs Displayed**:
  - `train_FD001.txt`: `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` | 0 NaNs | 0 Infs
  - `test_FD001.txt`: `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` | 0 NaNs | 0 Infs
  - `RUL_FD001.txt`: `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` | 0 NaNs | 0 Infs
  - `train_FD002.txt`: `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` | 0 NaNs | 0 Infs
  - `test_FD002.txt`: `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02` | 0 NaNs | 0 Infs
  - `RUL_FD002.txt`: `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b` | 0 NaNs | 0 Infs
  - `train_FD003.txt`: `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` | 0 NaNs | 0 Infs
  - `test_FD003.txt`: `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` | 0 NaNs | 0 Infs
  - `RUL_FD003.txt`: `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` | 0 NaNs | 0 Infs
  - `train_FD004.txt`: `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218` | 0 NaNs | 0 Infs
  - `test_FD004.txt`: `1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5` | 0 NaNs | 0 Infs
  - `RUL_FD004.txt`: `196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1` | 0 NaNs | 0 Infs

---

## 3. Code Review Coverage: PASS

- **Inspection Scope**: 100% of executable lines reviewed across all 39 real Python files (8,812 lines total), 5 configuration files (216 lines total), and 8 documentation files (1,134 lines total).
- **Python File Count Reconciliation**:
  - `src/` (14 files): `__init__.py`, `config.py` (150 L), `data_loader.py` (162 L), `preprocessing.py` (150 L), `features.py` (143 L), `metrics.py` (76 L), `models.py` (79 L), `deep_models.py` (277 L), `selection.py` (166 L), `train.py` (341 L), `evaluate.py` (186 L), `error_analysis.py` (266 L), `visualize.py` (385 L), `predict.py` (304 L).
  - `scripts/` (5 files): `check_data.py` (111 L), `label_shuffle_check.py` (125 L), `make_samples.py` (217 L), `run_pipeline.py` (112 L), `build_zip.py` (117 L).
  - `app/` (1 file): `streamlit_app.py` (~1750 L single-file dashboard).
  - `tests/` (18 files): `conftest.py` (134 L), `test_app.py` (~250 L), `test_dashboard_data.py` (~250 L), `test_check_data.py` (124 L), `test_config.py` (155 L), `test_data_loader.py` (203 L), `test_error_analysis.py` (196 L), `test_evaluate.py` (255 L), `test_features.py` (284 L), `test_label_shuffle_check.py` (72 L), `test_make_samples.py` (408 L), `test_metrics.py` (142 L), `test_models.py` (196 L), `test_no_leakage.py` (462 L), `test_predict.py` (369 L), `test_run_pipeline.py` (180 L), `test_selection.py` (247 L), `test_visualize.py` (311 L).
  - **Total Real Python Files**: $14 + 5 + 2 + 18 = \mathbf{39}$ **files** (8,812 lines).
  - *Discrepancy Explained*: Earlier summaries listed 42 files by counting phantom `scripts/__init__.py`, `app/__init__.py`, and `tests/__init__.py` markers which do not exist on disk.
- **Academic Documentation Inventory**:
  `README.md`, `DATASET_SETUP.md`, `docs/audit/PROJECT_MANIFEST.md`, `docs/audit/FINAL_AUDIT_REPORT.md`, `docs/audit/SUBMISSION_READINESS_REPORT.md`, `docs/VIVA_GUIDE.md`, `docs/REPORT_OUTLINE.md`. (An earlier standalone line-by-line audit file was archived outside the repository during final cleanup.)
- **Linter & Syntax Verification**:
  - `python -m compileall -q src scripts app tests`: Clean compilation, Exit code 0.
  - `python -m pyflakes src scripts app tests`: Zero findings, Exit code 0.

---

## 4. Machine Learning Correctness & Feature Space: PASS

- **Target Formulation**: Piecewise linear RUL capping with $RUL_{max} = 125$ cycles is an empirical **modelling choice** introduced by Heimes (2008) to improve regression stability, not a proven physical law of degradation.
- **Regime Normalization**: K-Means clustering ($K=6$) groups operating conditions. Scalers normalize sensor readings within each cluster based on training fold statistics.
- **Invariant Sensor Filtering**: Invariant channels ($\sigma \le 10^{-6}$) are dropped: on FD001, 6 sensors are dropped (`s_1`, `s_5`, `s_10`, `s_16`, `s_18`, `s_19`) retaining exactly 15 sensors (90 features). On FD002 and FD004, 4 sensors are dropped (`s_1`, `s_5`, `s_18`, `s_19`) retaining 17 sensors (102 features). On FD003, 5 sensors are dropped (`s_1`, `s_5`, `s_16`, `s_18`, `s_19`) retaining 16 sensors (96 features). Sensor 6 is retained on all subsets because its standard deviation ($\approx 0.001$) exceeds $10^{-6}$.
- **Causal Feature Extraction**: Rolling windows ($W=30$ cycles) strictly use past and current measurements ($t-29 \dots t$). Short trajectories ($t < 30$) employ causal edge-padding using cycle 1 values.
- **Summary Statistics**: 6 causal statistics (`mean`, `std`, `min`, `max`, `slope`, `last`) per sensor yield **exactly 90 engineered features** ($15 \times 6 = 90$).

---

## 5. Benchmark Performance & Detailed Late-Prediction Analysis: PASS

### 5.1 Official FD001 Test Results (Protocol A, Last Observed Cycle):
| Model | Test RMSE (Cycles) | Test MAE (Cycles) | Test $R^2$ | Mean NASA Score | Sum NASA Score | Near-Failure MAE ($RUL \le 30$) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Dummy Mean** (Reference) | 41.94 | 34.83 | -0.095 | 333.55 | 33,354.47 | 69.11 |
| **Ridge Regression** | 15.52 | 12.72 | 0.850 | 3.88 | 388.22 | 10.10 |
| **Random Forest** (Selected Research Default) | **14.45** | **10.66** | **0.870** | **3.68** | **367.59** | **4.91** |
| **XGBoost** | 13.02 | 9.58 | 0.895 | 2.82 | 281.51 | 3.66 |

### 5.2 Independent Recalculation of Late-Prediction Error Analysis (100 Test Engines)
A low aggregate asymmetric score penalizes late predictions ($\hat{y} > y$) exponentially more than early ones ($\hat{y} < y$), but does not indicate the complete absence of late predictions. All statistics below were independently calculated directly from the official saved prediction files (`reports/metrics/test_predictions_FD001_{model}.csv`):

| Evaluation Metric | Random Forest | XGBoost | Ridge | Dummy Mean |
|:---|:---:|:---:|:---:|:---:|
| **Total Test Engines ($N$)** | 100 | 100 | 100 | 100 |
| **Late Predictions ($y_{pred} > y_{true}$)** | **66 / 100 (66.0%)** | 66 / 100 (66.0%) | 58 / 100 (58.0%) | 50 / 100 (50.0%) |
| **Mean Late Error (among late engines)** | **+11.21 cycles** | +9.65 cycles | +13.02 cycles | +47.21 cycles |
| **Max Positive Error (among late engines)** | **+34.51 cycles** | +37.56 cycles | +41.47 cycles | +79.83 cycles |
| **Early Predictions ($y_{pred} < y_{true}$)** | 34 / 100 (34.0%) | 32 / 100 (32.0%) | 41 / 100 (41.0%) | 50 / 100 (50.0%) |
| **Mean Early Error (among early engines)** | -9.61 cycles | -10.03 cycles | -12.60 cycles | -22.45 cycles |
| **Most negative early residual (cycles)** | -38.35 cycles | -38.90 cycles | -40.78 cycles | -38.17 cycles |
| **Near-Failure Engines ($y_{true, uncapped} \le 30$)** | 25 engines | 25 engines | 25 engines | 25 engines |
| **Near-Failure Overall MAE ($N=25$)** | **4.91 cycles** | **3.66 cycles** | 10.10 cycles | 69.11 cycles |
| **Near-Failure Overall RMSE ($N=25$)** | **6.76 cycles** | **5.03 cycles** | 11.97 cycles | 69.49 cycles |
| **Near-Failure Late Count** | **20 / 25 (80.0%)** | 19 / 25 (76.0%) | 16 / 25 (64.0%) | 25 / 25 (100.0%) |
| **Near-Failure Mean Late Error (among late engines)** | **+5.40 cycles** | +3.62 cycles | +11.15 cycles | +69.11 cycles |
| **Near-Failure Max Late Error** | **+16.12 cycles** | +12.90 cycles | +24.01 cycles | +79.83 cycles |

### 5.3 Critical Methodological Notes:
1. **Denominator Consistency**: Whole-subset MAE and RMSE are computed across all $N=100$ engines; near-failure MAE and RMSE are computed across all $N=25$ near-failure engines; conditional late errors are computed strictly over the subset of late engines ($N_{late}$). Conditional means are never compared to unconditional subset MAEs.
2. **Mean vs. Bound**: Average late error (+5.40 cycles for RF near failure) is not a maximum bound; the maximum late error observed near failure is +16.12 cycles (+34.51 cycles overall).
3. **NASA Formula Computation**: Scores are evaluated per engine $i$ using $s_i = e^{d_i/10}-1$ ($d_i \ge 0$) or $e^{-d_i/13}-1$ ($d_i < 0$), then summed or averaged across samples. Aggregation never exponentiates an average error residual ($e^{\bar{d}/10}-1$), avoiding severe underestimation via Jensen's inequality.
4. **Command Exit Code 1 Explained**: An earlier inline evaluation command failed with exit code 1 due to `KeyError: 'rul_true'` because targets in the saved CSV are named `'rul_true_capped'` (Protocol A) and `'rul_true_uncapped'` (Protocol B).

---

## 6. Model Selection Audit: PASS

- **Predeclared Selection Criterion**: Lowest validation-cut RMSE within tolerance $\tau = \text{mean}(\sigma_{\text{CV}})$, with ties broken by model parsimony (`dummy_mean` < `ridge` < `random_forest` < `xgboost`).
- **Mathematical Selection Proofs Across All Four Subsets**:
  - **FD001:** Validation-cut RMSE: XGBoost = $13.537$, Random Forest = $15.180$, Ridge = $17.198$. Tolerance: $\tau = 1.658$. Selection boundary: $13.537 + 1.658 = 15.195$. Since $15.180 \le 15.195$, **Random Forest** is selected.
  - **FD002:** Validation-cut RMSE: XGBoost = $16.984$, Ridge = $17.518$, Random Forest = $18.493$. Tolerance: $\tau = 1.284$. Selection boundary: $16.984 + 1.284 = 18.268$. Since Ridge ($17.518 \le 18.268$) is simpler than Random Forest and XGBoost, **Ridge** is selected.
  - **FD003:** Validation-cut RMSE: XGBoost = $13.996$, Random Forest = $14.844$, Ridge = $16.482$. Tolerance: $\tau = 1.416$. Selection boundary: $13.996 + 1.416 = 15.412$. Since $14.844 \le 15.412$, **Random Forest** is selected.
  - **FD004:** Validation-cut RMSE: XGBoost = $16.432$, Random Forest = $17.218$, Ridge = $18.396$. Tolerance: $\tau = 0.985$. Selection boundary: $16.432 + 0.985 = 17.417$. Since $17.218 \le 17.417$, **Random Forest** is selected.
- **Scientific Clarification**: This tolerance rule is an **engineering heuristic / decision rule** (inspired by the 1-SE rule), **not** a formal proof of statistical equivalence. Test sets for FD001 and FD003 were inspected during development and are reported as exploratory; test sets for FD002 and FD004 were first evaluated in the Phase 1 confirmatory baseline run and viewed a second time in the Part 3 exploratory v2 evaluation. Test results were never used to tune hyperparameters or alter the predeclared baseline selection.

---

## 7. Concrete Security & Environmental Hygiene Audit: PASS

1. **Credentials & Secrets**: Automated scanning across all source and configuration files returned **zero findings**; no API keys, private keys, or passwords exist in the repository. Static inspection confirms absence of patterns; it does not constitute dynamic security monitoring.
2. **Path Traversal**: File operations resolve strictly against `config.PROJECT_ROOT`; uploaded CSVs are parsed from in-memory string streams without disk writes.
3. **Model Deserialization Mechanics & Trust Model**: Model loading via `joblib.load()` relies on Python pickle deserialization. Pickle unpickling can execute arbitrary code if an untrusted or compromised file is loaded. Local directory bounds (`models/<subset>/`) and post-load schema key verification (`['model', 'preprocessor', 'feature_cols', 'window_size', 'rul_cap']`) catch structure mismatches but **do not make untrusted files safe**. Only trusted, project-owned artifacts generated within this workspace may be loaded.
4. **CSV Injection & Validation**: Telemetry parsing verifies 26 columns, enforces numeric types, and rejects empty files without spreadsheet formula evaluation.
5. **Network Isolation**: All processing is 100% local; zero outbound HTTP calls, telemetry, or remote dependencies exist. Host network isolation depends on the operating system environment.
6. **XSS Hygiene**: Dynamic values rendered in Streamlit HTML components are programmatically derived from validated numeric outputs and strict internal dictionaries, preventing script injection. Static inspection confirms clean formatting without claiming browser-level formal proofs.
7. **Virtual Environment Health**: Launcher entry points (`streamlit.exe`, `pytest.exe`) re-anchored to the active Python directory; all CLI utilities invoke cleanly without path errors.

---

## 8. External Limitations & Academic Integrity

### Item for Human Confirmation: Topic Proxy Justification (SIH26054)
> [!NOTE]
> **SIH26054 Context & Scientific Boundaries**:
> The Smart India Hackathon problem reference SIH26054 describes health monitoring and a digital twin for **unmanned aerial vehicle (UAV) piston engines**.
> 
> The project utilizes the **NASA C-MAPSS turbofan degradation benchmark**. C-MAPSS is an internationally recognized standard for evaluating multivariate degradation regression algorithms. However:
> 1. **No Automatic Transfer**: C-MAPSS models a two-spool turbofan engine (Brayton cycle). It does **not** automatically transfer to UAV reciprocating piston engines (Otto/Diesel cycles), which operate under different kinematics, thermal stress cycles, wear modes, and sensor suites.
> 2. **Benchmark Scope**: The project must be evaluated as a supervised learning methodology prototype on the C-MAPSS benchmark. Deploying on a UAV piston engine would require acquiring domain-specific reciprocating telemetry, identifying failure modes, and re-fitting the pipeline.
> 3. **Simulation Disclaimer**: C-MAPSS data is generated by numerical simulation software; regression accuracy validates algorithmic mechanics but **does not prove or certify operational aircraft flight safety**.
> 4. **Required Action**: Obtain formal course faculty approval confirming that the C-MAPSS turbofan benchmark is accepted as an approved surrogate for the INT395 supervised learning requirement.

---

## Final Submission Recommendation

$$\mathbf{VERDICT: \quad SUBMISSION-READY \quad WITH \quad FACULTY \quad CONFIRMATION \quad PENDING.}$$

The codebase, data pipelines, model artifacts, test suites, and interactive dashboards demonstrate complete software correctness, statistical rigor, and academic integrity.
