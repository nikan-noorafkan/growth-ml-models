import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict

class CLVForecast:
    """Probabilistic BG/NBD & Gamma-Gamma Customer Lifetime Value (CLV/LTV) model."""
    
    def __init__(self, penalizer_coef: float = 0.01):
        self.penalizer_coef = penalizer_coef
        self.use_lifetimes = False
        
        try:
            from lifetimes import BetaGeoFitter, GammaGammaFitter
            self.bgf = BetaGeoFitter(penalizer_coef=penalizer_coef)
            self.ggf = GammaGammaFitter(penalizer_coef=penalizer_coef)
            self.use_lifetimes = True
        except ImportError:
            self.bgf = None
            self.ggf = None

    def fit_rfm_summary(self, summary_df: pd.DataFrame) -> "CLVForecast":
        """Fits BG/NBD and Gamma-Gamma models on RFM summary dataframe (frequency, recency, T, monetary_value)."""
        if self.use_lifetimes:
            self.bgf.fit(summary_df["frequency"], summary_df["recency"], summary_df["T"])
            repeat_customers = summary_df[summary_df["frequency"] > 0]
            if not repeat_customers.empty:
                self.ggf.fit(repeat_customers["frequency"], repeat_customers["monetary_value"])
        return self

    def predict_clv(self, summary_df: pd.DataFrame, time_months: int = 12, discount_rate: float = 0.01) -> pd.DataFrame:
        """Predicts N-month discounted CLV for each customer."""
        df = summary_df.copy()
        
        if self.use_lifetimes and self.bgf is not None and self.ggf is not None:
            # lifetimes time parameter in months (freq = 'M' or days/weeks)
            clv = self.ggf.customer_lifetime_value(
                self.bgf,
                df["frequency"],
                df["recency"],
                df["T"],
                df["monetary_value"],
                time=time_months,
                freq="M",
                discount_rate=discount_rate
            )
            df["predicted_clv"] = np.round(clv, 2)
        else:
            # Heuristic ARPU / RFM LTV fallback
            arpu = df["monetary_value"].fillna(df["monetary_value"].mean())
            expected_tx = df["frequency"] * (time_months / (df["T"].replace(0, 1)))
            df["predicted_clv"] = np.round(arpu * expected_tx / (1.0 + discount_rate), 2)
            
        # Segment into LTV Tiers (VIP, Mid-Tier, Low-Tier)
        q80 = np.percentile(df["predicted_clv"], 80)
        q20 = np.percentile(df["predicted_clv"], 20)
        
        tiers = pd.Series("Low-Tier LTV", index=df.index)
        tiers[df["predicted_clv"] >= q20] = "Mid-Tier LTV"
        tiers[df["predicted_clv"] >= q80] = "VIP Top 20%"
        df["ltv_tier"] = tiers
        
        return df
