# Repository Improvement Rules

These rules govern all modifications across the 5-part improvement series for the INT395 Aero-Engine RUL Prediction project. Every part must strictly adhere to these rules without exception.

- **R1:** No invented numbers. Every number in any document comes from a saved file in reports/metrics/ or from a command you ran in this session. Name the file or command next to it.
- **R2:** Test-set status. FD001 and FD003 test sets were viewed many times during development, so anything new on them is EXPLORATORY. FD002 and FD004 were viewed once each in the Phase 1 confirmatory run (see reports/test_view_log.md). Any new read of test_*.txt or RUL_*.txt must go through src/evaluate.py, be appended to reports/test_view_log.md (timestamp, command, purpose, confirmatory/exploratory), and may never be used to pick a model, hyperparameter, feature, RUL cap or window size.
- **R3:** Never modify data/raw/, existing models/<subset>/*.joblib, or existing files in reports/metrics/. New outputs go to new filenames or reports/extra/. If an old result must be regenerated, say why first and keep the old file as *_prev.
- **R4:** Keep engine-level splits, fold-wise preprocessing, causal windows, Protocol A/B and the predeclared selection rule (src/selection.py stays unchanged). Any alternative rule is added side by side and labelled post-hoc.
- **R5:** Negative or disappointing results stay in. Never hide or soften them.
- **R6:** Never edit or delete a test to make it pass, and never weaken an assertion. Fix the cause.
- **R7:** End of every part: run the full test suite (report exact passed/failed/skipped), run pyflakes, git commit, git tag after-part-N, append to IMPROVEMENT_LOG.md, and send a final message listing: done, not done, surprises, and any claim you could not verify.
- **R8:** No cosmetic work that does not improve evidence quality.
- **R9:**
  - Choose settings using validation-cut and CV out-of-fold results only.
  - Freeze the chosen configuration in a NEW file config_v2.yaml (config.yaml stays untouched so the baseline remains reproducible) and git-commit it BEFORE any v2 test score exists.
  - Score v2 on test exactly once per subset via src/evaluate.py, log it, and always show baseline (v1) beside v2 on the same engines. Report improvements AND regressions.
  - v2 outputs go to models_v2/<subset>/ and reports/extra/v2/.
