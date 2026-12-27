import numpy as np
import pandas as pd
from src.policy import three_way_split, choose_policy, budget_plan, bootstrap_intervals, subgroup_report
from src.survival import cox_row
from src.uplift import cumulative_gain

def test_split_disjoint():
    X=pd.DataFrame({"x": range(200)})
    y=pd.Series([0,1]*100)
    a,b,c,ya,yb,yc=three_way_split(X,y)
    assert [len(a),len(b),len(c)]==[120,40,40]
    assert not set(a.index)&set(b.index) and not set(a.index)&set(c.index) and not set(b.index)&set(c.index)
    assert set(a.index)|set(b.index)|set(c.index)==set(X.index)

def test_policy_selection_validation_only_and_no_loss():
    class Model:
        def predict_proba(self, X):
            p=np.repeat(.01,len(X))
            return np.column_stack([1-p,p])
    method, scores, table, chosen=choose_policy({"m":Model()},[1,2,3,4],[0,1,0,0])
    assert method=="m" and chosen["number_targeted"]==0

def test_budget_plan_respects_cost_and_avoids_negative_value():
    plan=budget_plan([.95,.8,.2,.01],28)
    assert plan.selected.sum()==2
    assert plan.loc[plan.selected,"row"].tolist()==[0,1]
    assert budget_plan([.01],1000).selected.sum()==0
    assert budget_plan([.95],0).selected.sum()==0

def test_bootstrap_reproducible():
    y=[0,0,1,1]; p=[.1,.3,.7,.8]
    one=bootstrap_intervals(y,p,repeats=20)
    assert one==bootstrap_intervals(y,p,repeats=20)
    assert one["roc_auc"]=={"lower":1.0,"upper":1.0}

def test_group_metrics_zero_support():
    X=pd.DataFrame({"gender":["Male","Female"],"SeniorCitizen":[0,1]})
    report=subgroup_report(X,[0,1],[0.1,.8],.5)
    assert report.loc[report.group=="Male","recall"].isna().all()

def test_uplift_gain_positive_when_treated_churn_less():
    frame=pd.DataFrame({"treatment":[0,1],"simulated_outcome":[1,0],"score":[2,1]})
    _,gain=cumulative_gain(frame,"score")
    assert gain[-1]>0

def test_single_customer_categorical_encoding_preserved():
    from src.survival import SURVIVAL_FEATURES
    row={col:"No" for col in SURVIVAL_FEATURES}
    row.update({"Contract":"Two year","SeniorCitizen":1,"MonthlyCharges":60})
    assert cox_row(pd.DataFrame([row])).iloc[0]["Contract_Two year"]==1
    assert "TotalCharges" not in SURVIVAL_FEATURES

def test_scoring_batch_ignores_outcomes_and_identifiers():
    from src.data import prepare_scoring_batch, RAW_FEATURES
    row={col:"No" for col in RAW_FEATURES}
    row.update({"Contract":"Month-to-month","InternetService":"DSL","SeniorCitizen":0,"tenure":12,"MonthlyCharges":60,"TotalCharges":720,"Churn":"Yes","customerID":"fake"})
    batch=prepare_scoring_batch(pd.DataFrame([row]))
    assert "Churn" not in batch and "customerID" not in batch
    assert batch.iloc[0].AverageCharges==60
    import pytest
    with pytest.raises(ValueError):
        prepare_scoring_batch(pd.DataFrame([{**row,"tenure":-1}]))
