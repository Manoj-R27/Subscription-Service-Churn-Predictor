"""Decision-policy evaluation. No test outcomes are used to choose a policy."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from .evaluate import BUSINESS_PARAMS, summary_metrics, threshold_analysis


def three_way_split(X, y, seed=42):
    development, test, yd, yt = train_test_split(X, y, test_size=.20, stratify=y, random_state=seed)
    train, validation, yr, yv = train_test_split(development, yd, test_size=.25, stratify=yd, random_state=seed)
    return train, validation, test, yr, yv, yt


def choose_policy(models, X_validation, y_validation):
    """Choose calibration by Brier score; choose action threshold on validation only."""
    scores = {name: summary_metrics(y_validation, model.predict_proba(X_validation)[:, 1])
              for name, model in models.items()}
    method = min(scores, key=lambda name: scores[name]["brier_score"])
    model = models[method]
    table = threshold_analysis(y_validation, model.predict_proba(X_validation)[:, 1])
    # Include a no-contact policy, so a loss-making intervention is never mandatory.
    from .evaluate import expected_net_benefit
    table = pd.concat([table, pd.DataFrame([expected_net_benefit(
        y_validation, model.predict_proba(X_validation)[:, 1], 1.01)])], ignore_index=True)
    chosen = table.sort_values(["net_benefit", "number_targeted"], ascending=[False, True]).iloc[0].to_dict()
    return method, scores, table, chosen


def bootstrap_intervals(y, probabilities, repeats=500, seed=42):
    """Stratified nonparametric intervals conditional on the fitted model."""
    y = np.asarray(y); p = np.asarray(probabilities)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Both outcome classes are required")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        draws.append([roc_auc_score(y[index], p[index]), average_precision_score(y[index], p[index]),
                      brier_score_loss(y[index], p[index])])
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return {name: {"lower": float(a), "upper": float(b)} for name, a, b in
            zip(["roc_auc", "average_precision", "brier_score"], lo, hi)}


def subgroup_report(X, y, probabilities, threshold):
    """Diagnostic only; group disparities are not a causal fairness conclusion."""
    rows = []
    outcomes = np.asarray(y); predicted = np.asarray(probabilities) >= threshold
    for column in ["gender", "SeniorCitizen"]:
        for group in sorted(X[column].unique()):
            mask = X[column].to_numpy() == group
            truth, pred = outcomes[mask], predicted[mask]
            positives, negatives = truth == 1, truth == 0
            rows.append({"attribute": column, "group": str(group), "n": int(mask.sum()),
                         "positive_n": int(positives.sum()), "negative_n": int(negatives.sum()),
                         "selection_rate": float(pred.mean()),
                         "recall": float(pred[positives].mean()) if positives.any() else None,
                         "false_positive_rate": float(pred[negatives].mean()) if negatives.any() else None,
                         "brier": float(brier_score_loss(truth, np.asarray(probabilities)[mask]))})
    return pd.DataFrame(rows)


def budget_plan(probabilities, budget, params=None):
    """Rank by modeled expected benefit without needing labels; equal cost per contact."""
    a = {**BUSINESS_PARAMS, **(params or {})}
    p = np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isfinite(budget) or budget < 0:
        raise ValueError("Valid probabilities and nonnegative budget required")
    cost = a["intervention_cost"] + a["contact_cost"]
    if not np.isfinite(cost) or cost <= 0:
        raise ValueError("Positive contact/intervention cost required")
    value = p * a["monthly_revenue"] * a["retention_effect"] * a["customer_lifetime_months"] - cost - (1-p)*a["false_positive_cost"]
    ranked = pd.DataFrame({"row": np.arange(len(p)), "churn_probability": p, "modeled_net_benefit": value})
    ranked = ranked.sort_values(["modeled_net_benefit", "row"], ascending=[False, True])
    ranked["selected"] = False
    eligible = ranked[ranked.modeled_net_benefit > 0].head(int(budget // cost)).index
    ranked.loc[eligible, "selected"] = True
    return ranked.reset_index(drop=True)
