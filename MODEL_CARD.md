# Model card — Customer Intelligence v3

**Intended use:** retrospective decision-support demonstration for a telecom retention analyst. The prediction target is observed churn status in the historical IBM Telco dataset; this is not a verified future-horizon forecast. Never use the model as the sole basis for denying services or imposing different prices.

## Evaluation boundaries
* Stratified 60% training / 20% validation / 20% test, with disjoint row indices.
* Five-fold CV inside training for preprocessing, search and calibration. Choose calibration by validation Brier score and a business threshold by validation net benefit. Freeze both before test evaluation.
* Final test metrics and 95% conditional stratified bootstrap intervals live in `artifacts/metadata.json`; subgroup diagnostics in `artifacts/subgroup_metrics.csv`. The public data has been used in earlier versions, so this is a reproducible retrospective split, not a new external cohort.
* The probability pertains to the dataset's churn label, not a verified probability of churn within a future month.

## Decisions and limitations
* Budget planner ranks expected incremental value based on explicitly assumed retention effect, revenue, lifetime and per-contact costs. It does not use outcomes or claim actual revenue.
* SHAP explains the underlying uncalibrated XGBoost log-odds, not exact calibrated probabilities. Associations are not causal.
* Survival analysis using the observational snapshot is illustrative; remove TotalCharges, which is strongly duration-dependent. Remaining survival is conditional on current tenure and not extrapolated past observed follow-up.
* Uplift is a synthetic randomized experiment, separate from a real campaign. Compare policies only using its held-out simulated rows; no real intervention effect is implied.
* Group diagnostics report coverage, recall, false positives and Brier score for gender and senior-citizen cohorts. These aren't a fairness certification. Real use requires representative external data, prospective validation, policy review, monitoring and local consent and governance.
