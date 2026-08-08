import pytest
import pandas as pd
from growthml.data import generate_transaction_dataset
from growthml.churn import build_rfm_features
from growthml.ltv import CLVForecast

def test_clv_forecast():
    df_tx = generate_transaction_dataset(n_customers=50, n_transactions=300)
    rfm = build_rfm_features(df_tx, user_col="customer_id", date_col="transaction_date", amount_col="monetary_value")
    rfm_summary = rfm.rename(columns={"recency_days": "recency", "monetary_avg": "monetary_value"})
    rfm_summary["T"] = rfm_summary["recency"] + 15
    
    clv = CLVForecast()
    clv.fit_rfm_summary(rfm_summary)
    res = clv.predict_clv(rfm_summary, time_months=12)
    
    assert "predicted_clv" in res.columns
    assert "ltv_tier" in res.columns
    assert (res["predicted_clv"] >= 0).all()
