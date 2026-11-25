# Test Set Viewing Log

This log records every evaluation of the official NASA C-MAPSS test sets (`test_*.txt` and `RUL_*.txt`).
Per the project integrity protocol, test-set evaluations are strictly confirmatory. Any subsequent design modifications
(such as feature engineering, hyperparameter tuning, RUL capping, or architecture changes) invalidate confirmatory status
and must be classified as exploratory.

## Log Entries

### 1. Pre-Phase 1 Historical Baseline
- **Date:** Prior to Phase 1 (Baseline)
- **Subsets Evaluated:** FD001, FD003
- **Status:** Evaluated multiple times during initial development; results established as baseline.

### 2. Phase 1 Confirmatory Run: FD002
- **Timestamp:** 2026-11-25T09:01:00+05:30
- **Command:** `python scripts/run_pipeline.py` (with frozen `config.yaml`, `subset: FD002`)
- **Event:** **FIRST EVALUATION of the FD002 test set.**
- **Configuration:** Frozen baseline (`rul_cap: 125`, `window_size: 30`, `condition_clusters: 6`, default model hyperparameters, un-tuned).
- **Purpose:** Unbiased confirmatory evaluation of multi-operating condition KMeans clustering and standard model pipelines.


### 3. Phase 1 Confirmatory Run: FD004
- **Timestamp:** 2026-11-25T09:22:30+05:30
- **Command:** `python scripts/run_pipeline.py` (with frozen `config.yaml`, `subset: FD004`)
- **Event:** **FIRST EVALUATION of the FD004 test set.**
- **Configuration:** Frozen baseline (`rul_cap: 125`, `window_size: 30`, `condition_clusters: 6`, default model hyperparameters, un-tuned).
- **Purpose:** Unbiased confirmatory evaluation of multi-condition + multi-fault (HPC + Fan degradation) C-MAPSS subset.

### Seed Study Exploratory Run: FD003 (Seed 101)
- **Timestamp:** 2026-11-29T08:07:47.472424+00:00
- **Command:** `python scripts/seed_study.py --subset FD003`
- **Event:** Re-evaluation of FD003 test set under seed 101.
- **Configuration:** Multi-seed evaluation across 5 seeds.
- **Purpose:** Exploratory stability assessment of test performance across random seeds.

### Seed Study Exploratory Run: FD003 (Seed 2024)
- **Timestamp:** 2026-11-29T08:10:02.861839+00:00
- **Command:** `python scripts/seed_study.py --subset FD003`
- **Event:** Re-evaluation of FD003 test set under seed 2024.
- **Configuration:** Multi-seed evaluation across 5 seeds.
- **Purpose:** Exploratory stability assessment of test performance across random seeds.

### Seed Study Exploratory Run: FD003 (Seed 7)
- **Timestamp:** 2026-11-29T08:12:10.992796+00:00
- **Command:** `python scripts/seed_study.py --subset FD003`
- **Event:** Re-evaluation of FD003 test set under seed 7.
- **Configuration:** Multi-seed evaluation across 5 seeds.
- **Purpose:** Exploratory stability assessment of test performance across random seeds.

### Seed Study Exploratory Run: FD003 (Seed 999)
- **Timestamp:** 2026-11-29T08:14:25.137661+00:00
- **Command:** `python scripts/seed_study.py --subset FD003`
- **Event:** Re-evaluation of FD003 test set under seed 999.
- **Configuration:** Multi-seed evaluation across 5 seeds.
- **Purpose:** Exploratory stability assessment of test performance across random seeds.

### Model Improvement v2 Evaluation: FD001
- **Timestamp:** 2026-11-29T09:54:31.978653+00:00
- **Command:** `python scripts/evaluate_v2.py --subset FD001`
- **Event:** Evaluation of FD001 test set under frozen config_v2.yaml.
- **Configuration:** `config_v2.yaml` (window_size: 40, rul_cap: 125, feature_set: v1).
- **Purpose:** Exploratory evaluation of Model Improvement v2 (Rule R9).

### Model Improvement v2 Evaluation: FD002
- **Timestamp:** 2026-11-29T10:02:46.714697+00:00
- **Command:** `python scripts/evaluate_v2.py --subset FD002`
- **Event:** Evaluation of FD002 test set under frozen config_v2.yaml.
- **Configuration:** `config_v2.yaml` (window_size: 40, rul_cap: 125, feature_set: v1).
- **Purpose:** Exploratory evaluation of Model Improvement v2 (Rule R9).

### Model Improvement v2 Evaluation: FD003
- **Timestamp:** 2026-11-29T10:05:53.443542+00:00
- **Command:** `python scripts/evaluate_v2.py --subset FD003`
- **Event:** Evaluation of FD003 test set under frozen config_v2.yaml.
- **Configuration:** `config_v2.yaml` (window_size: 40, rul_cap: 125, feature_set: v1).
- **Purpose:** Exploratory evaluation of Model Improvement v2 (Rule R9).

### Model Improvement v2 Evaluation: FD004
- **Timestamp:** 2026-11-29T10:16:54.045314+00:00
- **Command:** `python scripts/evaluate_v2.py --subset FD004`
- **Event:** Evaluation of FD004 test set under frozen config_v2.yaml.
- **Configuration:** `config_v2.yaml` (window_size: 40, rul_cap: 125, feature_set: v1).
- **Purpose:** Exploratory evaluation of Model Improvement v2 (Rule R9).
