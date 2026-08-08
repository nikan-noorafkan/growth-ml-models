import pytest
import pandas as pd
from growthml.data import generate_churn_dataset, generate_transaction_dataset
from growthml.churn import ChurnClassifier, build_rfm_features, SurvivalLTV

def test_churn_classifier():
    df = generate_churn_dataset(n_users=200)
    features = ["tenure_days", "sessions_last_30d", "support_tickets_30d", "monthly_spend", "days_since_last_login", "feature_adoption_score"]
    X = df[features]
    y = df["churned"]
    
    clf = ChurnClassifier(algorithm="random_forest")
    clf.fit(X, y)
    
    probs = clf.predict_proba(X)
    assert len(probs) == 200
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    
    metrics = clf.evaluate(X, y)
    assert "roc_auc" in metrics
    assert metrics["roc_auc"] >= 0.5
    
    tiers = clf.assign_risk_tiers(X)
    assert len(tiers) == 200
    assert set(tiers.unique()).issubset({"High Risk", "Medium Risk", "Low Risk"})

def test_rfm_builder():
    df_tx = generate_transaction_dataset(n_customers=50, n_transactions=200)
    rfm = build_rfm_features(df_tx, user_col="customer_id", date_col="transaction_date", amount_col="monetary_value")
    assert "recency_days" in rfm.columns
    assert "frequency" in rfm.columns
    assert "monetary_total" in rfm.columns
    assert len(rfm) <= 50

def test_survival_ltv():
    df = generate_churn_dataset(n_users=100)
    survival = SurvivalLTV()
    surv_table = survival.fit_kaplan_meier(df["tenure_days"], df["churned"])
    assert "survival_probability" in surv_table.columns
    assert survival.predict_survival_at(100) <= 1.0
