# Model Selection Rule: Audit, Defense, and Failure Modes

**Context:** Academic Defense & Technical Note  
**Applicability:** INT395 Supervised Learning Aero-Engine RUL Prediction (NASA C-MAPSS)  
**Primary Artifact:** `src/selection.py` (Rule v1, predeclared) & `src/selection_v2.py` (Rule v2, exploratory)  
**Supporting Evidence:** `reports/extra/selection_rule_audit.csv`, `reports/extra/validation_pool_bootstrap.csv`

---

## 1. What the Predeclared Rule Is
Before any model evaluation or test viewing, the selection protocol was fixed in code (`src/selection.py`):
1. **Best Model:** Model with the lowest validation-cut RMSE on the 20% holdout validation pool.
2. **Tolerance Band:** The mean cross-validation fold standard deviation across candidate models: $\tau = \text{mean}(\sigma_{\text{CV\_fold}})$.
3. **Eligible Set:** All models with $\text{RMSE}_{\text{val\_cut}} \le \text{RMSE}_{\text{best}} + \tau$.
4. **Tie-Breaking / Default Choice:** The simplest model in the predeclared complexity hierarchy: $\text{Ridge} < \text{Random Forest} < \text{XGBoost}$.

---

## 2. Why It Was Predeclared
In applied machine learning and safety-critical prognostic systems, selecting models after inspecting test performance is a major research-integrity flaw (post-hoc rationalization, data snooping, and researcher degrees of freedom). 

By fixing the decision boundary, tolerance formula, and complexity hierarchy *ex ante* in code, the selection decision reflects a disciplined engineering commitment: **Occam's razor**. We demand that an operationally complex model (like XGBoost or a deep neural net) prove itself decisively superior before accepting its computational overhead and opacity.

---

## 3. Where the Rule Selected a Less Accurate Model
On the official C-MAPSS test sets, XGBoost achieved the lowest Protocol A RMSE on **all four subsets**. However, the predeclared rule chose:
- **FD001:** Random Forest (Test RMSE 14.45 vs XGBoost 13.02; gap +1.43).
- **FD002:** **Ridge** (Test RMSE 16.12 vs XGBoost 13.49; gap +2.63). On Protocol B uncapped RUL, Ridge produced an RMSE of **28.85** vs XGBoost's **26.43** (gap +2.42). Ridge was the *worst* of all three candidate models on the test set.
- **FD003:** Random Forest (Test RMSE 14.36 vs XGBoost 13.45; gap +0.91).
- **FD004:** Random Forest (Test RMSE 15.50 vs XGBoost 15.24; gap +0.26).

---

## 4. How to Defend This in a Viva
If an examiner asks: *"Why did your system pick Ridge on FD002 when XGBoost is clearly superior?"*, the honest, evidenced answer is:

1. **Test-Set Discipline:** The selection rule never looked at test data. It operated strictly on training-side validation evidence.
2. **The Validation Evidence Did Not Distinguish Them:** On the 52 validation engines of FD002, the validation-cut RMSE of Ridge was 17.52 vs XGBoost's 16.98 (gap 0.53). The 95% engine-level paired bootstrap CI of this difference is **[-0.51, +1.50]**, which spans zero (`reports/extra/validation_pool_bootstrap.csv`). On the validation evidence available, Ridge was not statistically distinguishable from XGBoost.
3. **Adherence to Predeclared Protocol:** Under the predeclared rule, Ridge was inside the 1.28 tolerance band, and the complexity ordering mandated selecting the simpler linear model. Changing the rule post-hoc to retroactively force XGBoost would violate experimental integrity.

---

## 5. Where the Defense Stops Working (Honest Scientific Critique)
While defensible as an honest execution of a predeclared rule, the audit reveals three clear technical weaknesses:

1. **Overly Wide Tolerance Heuristic:** The rule used the raw fold standard deviation ($\sigma \approx 1.28$) rather than the standard error of the mean ($\text{SE} = \sigma / \sqrt{5} \approx 0.57$). Fold standard deviation measures between-fold dispersion rather than estimation uncertainty of the mean, creating an overly lenient tolerance band that allowed an inferior linear model to qualify.
2. **Small Validation Pool & Sampling Instability:** A 20% validation split (20 engines on FD001/3, 52 on FD002) is noisy. Multi-seed studies (`scripts/seed_study.py`) demonstrate that on FD001, the predeclared choice flips between Random Forest (3/5), Ridge (1/5), and XGBoost (1/5) across random seeds (a 40% flip rate).
3. **Physical Blindspot of Linear Models:** In multi-operating regimes (FD002/FD004), degradation dynamics are strongly nonlinear across altitude/Mach regimes. Ridge's inability to model condition transitions causes catastrophic tail errors when RUL is uncapped (Protocol B RMSE 28.85).

---

## 6. The Exploratory Alternative: Selection Rule v2
In a post-hoc exploratory audit (designed after test outcomes were known), **Selection Rule v2** (`src/selection_v2.py`) was formulated using only training-side cross-validation:
- **Evidence Base:** 5-fold CV cut RMSE mean across the full 80% CV pool (80–208 engines).
- **Tolerance:** 1-SE rule ($\tau = \text{mean}(\sigma_{\text{CV}} / \sqrt{5})$).

Under Rule v2, **XGBoost is selected on all four subsets** (FD001: 14.99 vs $\tau=0.74$; FD002: 17.55 vs $\tau=0.57$; FD003: 14.93 vs $\tau=0.63$; FD004: 16.52 vs $\tau=0.44$). Neither Ridge nor Random Forest falls within the 1-SE band on any subset. Rule v2 successfully aligns training selection with test reality, but is documented strictly as *post-hoc exploratory* to preserve the integrity of the original study.
