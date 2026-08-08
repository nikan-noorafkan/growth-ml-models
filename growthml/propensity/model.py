import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from typing import Dict, Any

class PropensityScorer:
    """Lead Conversion & Action Propensity Scoring Model with Decile Lift evaluation."""
    
    def __init__(self, algorithm: str = "gradient_boosting", random_state: int = 42):
        self.algorithm = algorithm
        self.random_state = random_state
        
        if algorithm == "logistic":
            self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        elif algorithm == "random_forest":
            self.model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        else:
            self.model = GradientBoostingClassifier(random_state=random_state)
            
        self.is_fitted = False
        self.feature_names = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PropensityScorer":
        """Fits conversion propensity model."""
        self.feature_names = list(X.columns)
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_propensity(self, X: pd.DataFrame) -> np.ndarray:
        """Calculates conversion propensity scores (0.0 to 1.0)."""
        if not self.is_fitted:
            raise ValueError("Model is not fitted.")
        return np.round(self.model.predict_proba(X)[:, 1], 4)

    def assign_propensity_tier(self, X: pd.DataFrame) -> pd.Series:
        """Assigns leads into High, Medium, or Low Propensity tiers."""
        scores = self.predict_propensity(X)
        q_high = np.percentile(scores, 75)
        q_low = np.percentile(scores, 35)
        
        tiers = pd.Series("Low Propensity", index=X.index)
        tiers[scores >= q_low] = "Medium Propensity"
        tiers[scores >= q_high] = "High Propensity"
        return tiers

    def recommend_next_best_action(self, X: pd.DataFrame) -> pd.Series:
        """Recommends next-best-action routing based on conversion likelihood."""
        tiers = self.assign_propensity_tier(X)
        actions = pd.Series("Standard Nurture Campaign", index=X.index)
        actions[tiers == "Medium Propensity"] = "Send Discount Offer / Case Study"
        actions[tiers == "High Propensity"] = "Immediate Direct Sales Outreach"
        return actions

    def compute_decile_lift_table(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Generates Decile Lift Table comparing top deciles to average baseline conversion."""
        scores = self.predict_propensity(X)
        df_eval = pd.DataFrame({"score": scores, "converted": y}).sort_values("score", ascending=False)
        
        df_eval["decile"] = pd.qcut(df_eval["score"].rank(method="first", ascending=False), q=10, labels=range(1, 11))
        
        baseline_rate = y.mean()
        
        summary = df_eval.groupby("decile").agg(
            lead_count=("converted", "count"),
            conversions=("converted", "sum"),
            conv_rate=("converted", "mean")
        ).reset_index()
        
        summary["lift"] = np.round(summary["conv_rate"] / (baseline_rate + 1e-9), 2)
        summary["cum_conversions"] = summary["conversions"].cumsum()
        summary["cum_gain_pct"] = np.round(summary["cum_conversions"] / (y.sum() + 1e-9) * 100, 2)
        
        return summary
