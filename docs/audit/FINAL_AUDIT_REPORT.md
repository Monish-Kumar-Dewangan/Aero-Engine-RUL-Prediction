# Final audit report

> **Document Status:** Historical milestone audit report (November 8–22, 2026) kept for the record; see `docs/audit/FINAL_AUDIT_V2.md` for the current audit.

**Readiness: B — software verified; residual data and scope limitations remain.** The FD001 saved experiment, its prediction files, and the source data for all four C-MAPSS subsets were checked on Windows. The project was not retrained or re-evaluated against the already inspected FD001 test set during this audit. Test results below are independent recalculations of the existing saved predictions.

Audit date: 8 November 2026. Workspace: Windows, Python 3.13.1 (64-bit). Versions: pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.9.1, XGBoost 3.4.1, Matplotlib 3.11.2, joblib 1.6.0, Streamlit 1.67.0, PyYAML 6.0.3, pytest 9.2.0, Pyflakes 4.1.0. PyTorch is absent and optional deep-model tests were skipped.

## Work completed

- `src/predict.py`: recognized a complete named CSV header and associated values with those names before normalizing the 26 columns. A new regression test covers reversed headers and prediction equivalence. Headerless uploads still use positional C-MAPSS order.
- `src/error_analysis.py`: near-failure evaluation now always filters uncapped truth at `true_rul <= 30`; it no longer inherits the configurable dashboard critical threshold. The error metrics use the saved clipped predictions. Tests cover uncapped truth above the label cap and a dashboard threshold changed to 10.
- `src/visualize.py`: verified the nine figure families (engine-length distribution, RUL-cap example, sensor/RUL correlations, sensor trends, prediction-vs-truth, residuals, error-by-RUL-bin, engine trajectories, model comparison). Re-rendering from saved data wrote 21 PNGs (four EDA, four per each of three required models plus Dummy Mean, and one comparison). No test files are read by the visualizer.
- Updated README results and limits, dataset setup facts, viva answers, this report, and the ZIP manifest. The manifest was regenerated from `scripts/build_zip.py`'s allowlist (53 entries).
- Preserved engine-level splits, fresh fold preprocessing, train-only fitted statistics, causal windows, test-loader restrictions, Protocol A/B, and the predeclared simplicity/tolerance selection rule. No model settings, model features, or training code were retuned.

## FD001 saved experiment: independent metric verification

Settings: cap 125, window 30, seed 42; 100 test engines, one final-window prediction per engine. Every saved validation, OOF, and test prediction was checked for finite values and `clip(raw, 0, 125) == clipped`. MAE, RMSE, R2, and both NASA score forms were recalculated directly from CSV predictions; all matched the comparison/metric tables (absolute/relative tolerance 1e-9). CV fold RMSEs were recalculated by GroupKFold engine membership and matched saved fold summaries; the largest difference was 3.4e-8 (XGBoost floating-point serialization).

| Model | Validation cut RMSE | CV OOF cut RMSE | Test A MAE / RMSE / R2 / NASA mean | Test B MAE / RMSE / R2 / NASA mean |
|---|---:|---:|---|---|
| Ridge | 17.198 | 16.527 | 12.721 / 15.516 / 0.8501 / 3.882 | 13.791 / 16.951 / 0.8336 / 4.456 |
| Random Forest | 15.180 | 17.111 | 10.664 / 14.447 / 0.8700 / 3.676 | 11.734 / 15.539 / 0.8602 / 3.994 |
| XGBoost | 13.537 | 15.075 | 9.579 / 13.015 / 0.8945 / 2.815 | 10.649 / 14.199 / 0.8832 / 3.125 |
| Dummy Mean | 42.328 | 41.383 | 34.830 / 41.942 / -0.0954 / 333.545 | 35.900 / 43.067 / -0.0741 / 336.292 |

Protocol A scores capped truth against clipped predictions; Protocol B scores uncapped truth against the same clipped predictions. The predeclared selection rule picks Random Forest: the mean CV cut standard deviation tolerance is 1.658, and Random Forest's validation-cut RMSE is within tolerance of XGBoost's minimum while being simpler. The test scores are not used in this decision.

Near-failure analysis uses the uncapped true RUL threshold of 30. The test set has 25 such engines. Test MAE on this slice: Ridge 10.096, Random Forest 4.906, XGBoost 3.663, Dummy Mean 69.109 cycles. This slice is a descriptive check, not a model-selection criterion.

## Data integrity

`python scripts/check_data.py --all` found all 12 expected files. The actual loaders parsed all subsets as 26-column numeric tables with no non-finite values, strictly increasing cycle order within engines, and matching test-engine/RUL counts:

| Subset | Train rows / engines | Test rows / engines | RUL values |
|---|---:|---:|---:|
| FD001 | 20,631 / 100 | 13,096 / 100 | 100 |
| FD002 | 53,759 / 260 | 33,991 / 259 | 259 |
| FD003 | 24,720 / 100 | 16,596 / 100 | 100 |
| FD004 | 61,249 / 249 | 41,214 / 248 | 248 |

These checks establish file structure and internal alignment. They do not independently establish the provenance or licence of the local files; `DATASET_SETUP.md` documents this limitation.

## Verification commands and observed results

- `python -m pytest tests -q` — 456 passed, 2 skipped (optional PyTorch-dependent cases), 0 failed. Collection: 458 cases. This suite includes Streamlit `AppTest`, leakage guards, and the nine visualization families.
- `python -m compileall -q src scripts app tests` — exit 0.
- `python -m pyflakes src scripts app tests` — no findings, exit 0.
- `python scripts/check_data.py --all` — all 12 files found.
- `python scripts/label_shuffle_check.py` — pass: baseline RMSE 41.96, true-label RMSE 15.83 (0.38x baseline), shuffled-label RMSE 42.25 (1.01x baseline; mean of 3).
- `python -m src.error_analysis` — regenerated 20 source/model error-analysis tables from saved prediction files; no model fitting or test-file reads.
- `python -m src.visualize` — generated 21 figures from training data and saved predictions.
- `python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8765 --browser.gatherUsageStats false`, then `Invoke-WebRequest http://localhost:8765/_stcore/health` — HTTP 200, body `ok`; process stopped cleanly. Browser rendering was not manually inspected.
- Independent Python audit — all four models' val-cut, val-window, CV OOF cut/window and Protocol A/B metrics matched saved tables; raw/clipped outputs matched clipping; five-fold summaries verified; selection outcome matched the predeclared rule; all four datasets parsed and aligned.

The first targeted regression run exposed an `AttributeError` when a headerless CSV row contained an empty field. The header detector was corrected to treat non-string cells as non-header content; the targeted tests then passed.

## Packaging status and limitations

The deterministic allowlist intentionally excludes source datasets, trained model artifacts, saved prediction/metric CSVs, generated figures, sample data, caches, credentials and virtual environments. The README and this report retain the verified FD001 summary. The archive contains 53 manifest-listed files under one `aero-engine-rul/` directory.

Remaining limitations:

- C-MAPSS is simulated turbofan data and may not match the university's piston-engine UAV topic; faculty approval is not documented.
- Local data provenance/licence was not independently verified. Dataset-to-test-engine RUL pairing follows the documented file-order convention.
- Test truncation behavior is not established by this experiment; simulated cuts are an approximation. The 100-engine test estimate is noisy.
- PyTorch/deep-model tests, macOS/other Python and dependency versions, and manual browser rendering were not verified.
- Test results were already inspected before the fixes. Changes after inspection were limited to CSV header mapping, fixed-threshold uncapped near-failure analysis, generated analysis/figures, and documentation. No training or model selection was repeated against test results.

No requested software checks are blocked. Overall label B reflects the data/topic provenance and unverified platform limitations, not a failing check.

---

## Audit Addendum: 22 November 2026 (Phases 1–6 Improvements)

A rigorous 6-phase enhancement cycle was executed autonomously without rebuilding the core pipeline or changing the predeclared parsimony selection rule. All non-negotiable rules (no test set leakage, causal windows, engine-level splits, strict protocol separation, no invented numbers) were upheld.

### 1. Unified Single Dashboard Architecture (Phase 1)
- **One-File Rule Enforced**: `app/` strictly holds `streamlit_app.py` and `sample_data/`. Redundant files (`streamlit_app2.py`, `streamlit_app3.py`, `tests/test_app2.py`, and `__pycache__`) were removed.
- **Dark Theme Config**: Added `.streamlit/config.toml` configuring dark theme and `gatherUsageStats = false`.
- **Test Harness**: Created `tests/test_app.py` (15 tests) and `tests/test_dashboard_data.py` (16 tests). Updated `tests/test_no_leakage.py` with an `app/` loader scan and import allowlist check.
- **Visual Evidence**: Captured 16 fresh high-resolution screenshots across 8 pages at both `1366x768` and `1920x1080` viewports in `reports/figures/screenshots/`.

### 2. Statistical Evidence & Multi-Seed Study (Phase 2)
- Authored `scripts/seed_study.py` and verified its unit test suite `tests/test_seed_study.py` (3 passed).
- Evaluated Ridge, Random Forest, and XGBoost across 5 random seeds (`42, 101, 2024, 7, 999`):
  - **Validation-Cut RMSE (Mean ± Std)**: XGBoost $13.62 \pm 0.93$, Random Forest $14.56 \pm 0.93$, Ridge $15.89 \pm 1.05$.
  - **Official Test Protocol A RMSE (Mean ± Std)**: XGBoost $13.35 \pm 0.14$, Random Forest $14.60 \pm 0.20$, Ridge $15.52 \pm 0.00$.
- **Paired Bootstrap Comparison (2,000 resamples, RF vs XGB)**:
  - Point difference: $1.432$ cycles; Bootstrap mean: $1.449$ cycles ($\sigma = 0.627$).
  - 95% Confidence Interval: $[0.251, 2.664]$ cycles.
  - Defense justification: Although the 100-engine test sample shows a point difference favoring XGBoost, the difference is within the cross-validation standard deviation tolerance ($\tau = 1.66$ cycles). Random Forest is chosen by the predeclared parsimony rule.

### 3. Multi-Subset Generalization: FD003 Robustness (Phase 3)
- Evaluated subset **FD003** (2 fault modes, single operating condition) through `scripts/run_pipeline.py`:
  - Sensor filtering dynamically kept 16 sensors (retaining sensor 10, which was invariant in FD001).
  - Validation-cut RMSE: XGBoost $14.00$, Random Forest $14.84$ (CV tolerance $\tau = 1.416$ cycles).
  - Predeclared selection outcome: **Random Forest** selected as default model in FD003 as well.
  - Test Protocol A RMSE: XGBoost $13.45$ cycles, Random Forest $14.36$ cycles, Ridge $16.21$ cycles, Dummy Mean $43.70$ cycles.
  - Test Protocol B RMSE: XGBoost $15.05$ cycles, Random Forest $16.17$ cycles, Ridge $17.99$ cycles, Dummy Mean $45.07$ cycles.
  - Models and reports safely saved side-by-side with FD001 in `models/FD003/`, `reports/metrics/*FD003*`, and `reports/figures/*FD003*`.

### 4. History Length Error Dynamics & Late-Prediction Bias (Phase 4)
- Authored `scripts/history_length_study.py` and unit test `tests/test_history_length_study.py` (passed).
- Evaluated prediction error across increasing observed history lengths on test engines:
  - Saved metric table: `reports/metrics/history_length_error_FD001.csv`.
  - Saved 2-panel publication figure: `reports/figures/history_length_error_FD001.png` (509.8 KB; generated locally by `python scripts/history_length_study.py`, excluded from compact archive).
  - Revealed late-prediction bias on FD001 official test Protocol A (Random Forest 66%, XGBoost 66%, Ridge 58%) and demonstrated why the asymmetric NASA loss function is critical for maintenance risk management.

### 5. Reproducibility & Viva Preparation (Phase 5)
- Expanded `docs/VIVA_GUIDE.md` with questions Q16–Q19.
- Updated `docs/REPORT_OUTLINE.md` (moved from `report/REPORT_TEMPLATE.md`) with real empirical metrics from saved CSV outputs.
- Synchronized `docs/audit/PROJECT_MANIFEST.md` and verified clean environment packaging.

### 6. Four-Subset Confirmatory Verification & Unified Evidence Table (Part 1)
- Phase 1 confirmatory evaluation executed on FD002 and FD004 with frozen baseline `v1` configuration (subsequently viewed a second time in the Part 3 exploratory `v2` evaluation; both logged in `reports/test_view_log.md`).
- Multi-regime clustering ($K=6$) verified on FD002 and FD004, retaining 17 sensors (102 flat features per window).
- Predeclared parsimony selection outcomes across all four subsets:
  - **FD001:** `random_forest` (val-cut 15.180 vs XGBoost 13.537, $\tau = 1.658$)
  - **FD002:** `ridge` (val-cut 17.518 vs XGBoost 16.984, $\tau = 1.284$; Ridge is simpler and inside tolerance)
  - **FD003:** `random_forest` (val-cut 14.844 vs XGBoost 13.996, $\tau = 1.416$)
  - **FD004:** `random_forest` (val-cut 17.218 vs XGBoost 16.432, $\tau = 0.985$)
- Lowest point test RMSE achieved by `xgboost` across all four subsets (FD001: 13.015, FD002: 13.492, FD003: 13.448, FD004: 15.240). On FD003, XGBoost yields higher test NASA score (5.668) than Random Forest (4.684).
- Authored `scripts/build_results_table.py` and unit test `tests/test_build_results_table.py` (4 passed), generating `reports/extra/results_all_subsets.csv` and `reports/extra/results_all_subsets.md`.
- Test suite expanded to 478 tests (478 passed, 0 skipped, 0 failed in 220.64s). Established `docs/IMPROVEMENT_RULES.md` and `docs/IMPROVEMENT_LOG.md`.

