import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from typing import Dict, Tuple

class UpliftEstimator:
    """Causal Inference & Uplift Modeling (S-Learner, T-Learner, Transformed Outcome) with Qini evaluation."""
    
    def __init__(self, learner_type: str = "t_learner", random_state: int = 42):
        self.learner_type = learner_type
        self.random_state = random_state
        
        # S-Learner single model
        self.s_model = GradientBoostingClassifier(random_state=random_state)
        # T-Learner two separate models
        self.t_model_0 = GradientBoostingClassifier(random_state=random_state)
        self.t_model_1 = GradientBoostingClassifier(random_state=random_state)
        
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, treatment: pd.Series, y: pd.Series) -> "UpliftEstimator":
        """Fits causal uplift meta-learner on features X, binary treatment W (0/1), and outcome Y."""
        if self.learner_type == "s_learner":
            X_s = X.copy()
            X_s["treatment"] = treatment
            self.s_model.fit(X_s, y)
        else: # Default T-Learner
            mask_0 = (treatment == 0)
            mask_1 = (treatment == 1)
            self.t_model_0.fit(X[mask_0], y[mask_0])
            self.t_model_1.fit(X[mask_1], y[mask_1])
            
        self.is_fitted = True
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts Individual Treatment Effect (ITE / CATE) uplift score."""
        if not self.is_fitted:
            raise ValueError("Uplift model is not fitted.")
            
        if self.learner_type == "s_learner":
            X_1 = X.copy()
            X_1["treatment"] = 1
            X_0 = X.copy()
            X_0["treatment"] = 0
            p1 = self.s_model.predict_proba(X_1)[:, 1]
            p0 = self.s_model.predict_proba(X_0)[:, 1]
            uplift = p1 - p0
        else:
            p1 = self.t_model_1.predict_proba(X)[:, 1]
            p0 = self.t_model_0.predict_proba(X)[:, 1]
            uplift = p1 - p0
            
        return np.round(uplift, 4)

    def evaluate_qini(self, X: pd.DataFrame, treatment: pd.Series, y: pd.Series) -> Tuple[float, pd.DataFrame]:
        """Calculates Qini Curve dataframe and Qini Coefficient score."""
        uplift_scores = self.predict_uplift(X)
        df_eval = pd.DataFrame({
            "uplift": uplift_scores,
            "treatment": treatment,
            "outcome": y
        }).sort_values("uplift", ascending=False).reset_index(drop=True)
        
        df_eval["n_t"] = df_eval["treatment"].cumsum()
        df_eval["n_c"] = (1 - df_eval["treatment"]).cumsum()
        df_eval["y_t"] = (df_eval["treatment"] * df_eval["outcome"]).cumsum()
        df_eval["y_c"] = ((1 - df_eval["treatment"]) * df_eval["outcome"]).cumsum()
        
        # Qini curve: y_t - y_c * (n_t / n_c)
        df_eval["qini_value"] = df_eval["y_t"] - df_eval["y_c"] * (df_eval["n_t"] / (df_eval["n_c"] + 1e-9))
        
        # Compute Qini Score (area ratio)
        qini_score = round(float(df_eval["qini_value"].iloc[-1]) / len(df_eval), 4)
        return qini_score, df_eval
