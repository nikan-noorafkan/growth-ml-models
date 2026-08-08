import pandas as pd
import numpy as np
from datetime import datetime

def build_rfm_features(df: pd.DataFrame, user_col: str = "user_id", date_col: str = "transaction_date", amount_col: str = "monetary_value", reference_date: datetime = None) -> pd.DataFrame:
    """Builds Recency, Frequency, and Monetary (RFM) features from transaction event history."""
    if reference_date is None:
        reference_date = pd.to_datetime(df[date_col]).max() + pd.Timedelta(days=1)
        
    df[date_col] = pd.to_datetime(df[date_col])
    
    rfm = df.groupby(user_col).agg(
        recency_days=(date_col, lambda x: (reference_date - x.max()).days),
        frequency=(date_col, "count"),
        monetary_total=(amount_col, "sum"),
        monetary_avg=(amount_col, "mean")
    ).reset_index()
    
    # Calculate RFM scores (1 to 5 scale)
    rfm["r_score"] = pd.qcut(rfm["recency_days"].rank(method="first", ascending=False), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary_total"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    rfm["rfm_composite"] = rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)
    return rfm
