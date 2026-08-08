import pandas as pd
import numpy as np
from typing import Dict, Tuple

class SurvivalLTV:
    """Non-parametric & parametric Survival Model for Customer Tenure & Retention hazard."""
    
    def __init__(self):
        self.survival_table = None

    def fit_kaplan_meier(self, tenure: pd.Series, churned: pd.Series) -> pd.DataFrame:
        """Calculates Kaplan-Meier survival probabilities over customer tenure days."""
        df = pd.DataFrame({"tenure": tenure, "churned": churned}).sort_values("tenure")
        
        unique_times = np.sort(df["tenure"].unique())
        n_at_risk = len(df)
        surv_prob = 1.0
        
        records = []
        for t in unique_times:
            sub = df[df["tenure"] == t]
            d_t = sub["churned"].sum() # number of events (churns)
            n_t = len(df[df["tenure"] >= t]) # at risk
            
            if n_t > 0:
                surv_prob *= (1.0 - d_t / n_t)
                
            records.append({
                "tenure_days": t,
                "at_risk": n_t,
                "churn_events": d_t,
                "survival_probability": round(surv_prob, 4)
            })
            
        self.survival_table = pd.DataFrame(records)
        return self.survival_table

    def predict_survival_at(self, tenure_day: int) -> float:
        """Estimates probability that user survives (remains active) up to tenure_day."""
        if self.survival_table is None:
            raise ValueError("Kaplan-Meier survival table not fitted yet.")
            
        sub = self.survival_table[self.survival_table["tenure_days"] <= tenure_day]
        if sub.empty:
            return 1.0
        return float(sub.iloc[-1]["survival_probability"])
