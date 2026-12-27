import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

from .data import BASE_CATEGORICAL_COLUMNS

SURVIVAL_FEATURES = BASE_CATEGORICAL_COLUMNS + ["MonthlyCharges"]


def fit_survival(frame):
    km = KaplanMeierFitter().fit(frame["tenure"], event_observed=frame["Churn"], label="All customers")
    grouped_curves = {}
    for column in ["Contract", "InternetService"]:
        grouped_curves[column] = {}
        for value, group in frame.groupby(column):
            estimator = KaplanMeierFitter().fit(group["tenure"], group["Churn"], label=str(value))
            grouped_curves[column][value] = estimator
    cox_data = pd.get_dummies(frame[SURVIVAL_FEATURES], drop_first=False, dtype=float)
    cox_data["tenure"] = frame["tenure"]
    cox_data["Churn"] = frame["Churn"]
    cox = CoxPHFitter(penalizer=0.1)
    cox.fit(cox_data, duration_col="tenure", event_col="Churn")
    hazards = cox.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].rename(
        columns={"exp(coef)": "hazard_ratio", "exp(coef) lower 95%": "lower_95", "exp(coef) upper 95%": "upper_95", "p": "p_value"}
    ).reset_index(names="feature")
    return km, grouped_curves, cox, hazards


def cox_row(frame):
    """Encode a customer row with the same columns used to fit the Cox model."""
    encoded = pd.get_dummies(frame[SURVIVAL_FEATURES], drop_first=False, dtype=float)
    return encoded


def survival_estimate(cox, customer_features, horizons=(6, 12, 24), current_tenure=0):
    """Conditional remaining survival; do not extrapolate beyond observed follow-up."""
    row = pd.DataFrame([customer_features])
    max_time = float(cox.baseline_survival_.index.max())
    times = [float(current_tenure)] + [float(current_tenure + h) for h in horizons if current_tenure + h <= max_time]
    if current_tenure > max_time:
        return {"survival_probability": {str(h): None for h in horizons}, "median_months": None}
    surv = cox.predict_survival_function(row, times=times).iloc[:, 0]
    denominator = float(surv.iloc[0])
    result = {str(h): (float(np.clip(surv.loc[current_tenure+h] / denominator, 0, 1))
                       if current_tenure+h <= max_time and denominator > 0 else None) for h in horizons}
    return {"survival_probability": result, "median_months": None}


def estimate_median_time(cox, customer_features, high_risk_probability, risk_cutoff=0.5):
    if high_risk_probability < risk_cutoff:
        return None
    median = cox.predict_median(pd.DataFrame([customer_features]))
    return float(median.iloc[0] if hasattr(median, "iloc") else median)
