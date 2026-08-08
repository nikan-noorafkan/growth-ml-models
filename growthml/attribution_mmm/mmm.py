import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from typing import Dict, List, Tuple

class MediaMixModel:
    """Bayesian Media Mix Model (MMM) with Geometric Adstock & Hill Saturation transformations."""
    
    def __init__(self, alpha_adstock: float = 0.6, gamma_saturation: float = 0.5):
        self.alpha_adstock = alpha_adstock
        self.gamma_saturation = gamma_saturation
        self.model = Ridge(alpha=1.0)
        self.channels = []
        self.is_fitted = False

    @staticmethod
    def geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
        """Applies Geometric Adstock carryover transformation."""
        adstocked = np.zeros_like(x, dtype=float)
        adstocked[0] = x[0]
        for t in range(1, len(x)):
            adstocked[t] = x[t] + alpha * adstocked[t-1]
        return adstocked

    @staticmethod
    def hill_saturation(x: np.ndarray, gamma: float) -> np.ndarray:
        """Applies Diminishing Returns Hill Saturation curve."""
        half_max = np.median(x) + 1e-9
        return (x ** gamma) / (half_max ** gamma + x ** gamma + 1e-9)

    def fit(self, df_spend: pd.DataFrame, channel_cols: List[str], target_col: str) -> "MediaMixModel":
        """Fits MMM regression on adstocked + saturated marketing channel spend."""
        self.channels = channel_cols
        X_trans = np.zeros((len(df_spend), len(channel_cols)))
        
        for idx, col in enumerate(channel_cols):
            spend = df_spend[col].values
            adstocked = self.geometric_adstock(spend, self.alpha_adstock)
            saturated = self.hill_saturation(adstocked, self.gamma_saturation)
            X_trans[:, idx] = saturated
            
        y = df_spend[target_col].values
        self.model.fit(X_trans, y)
        self.is_fitted = True
        return self

    def get_channel_roi(self, df_spend: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Computes incremental ROI and elasticity curves per channel."""
        if not self.is_fitted:
            raise ValueError("MMM Model is not fitted.")
            
        total_target = df_spend[target_col].sum()
        coefs = self.model.coef_
        
        records = []
        for idx, col in enumerate(self.channels):
            spend = df_spend[col].sum()
            contrib = max(0.0, float(coefs[idx]) * float(spend))
            roi = round(contrib / (spend + 1e-9), 2)
            records.append({
                "channel": col,
                "total_spend": round(spend, 2),
                "marginal_coefficient": round(float(coefs[idx]), 4),
                "estimated_roi": roi,
            })
            
        return pd.DataFrame(records).sort_values("estimated_roi", ascending=False).reset_index(drop=True)
