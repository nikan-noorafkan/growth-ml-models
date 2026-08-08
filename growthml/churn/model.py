import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, classification_report
from typing import Dict, Any, Tuple, Optional

class ChurnClassifier:
    """Predictive Growth Churn Classifier supporting Logistic, Random Forest, & Gradient Boosting."""
    
    def __init__(self, algorithm: str = "random_forest", random_state: int = 42):
        self.algorithm = algorithm
        self.random_state = random_state
        
        if algorithm == "logistic":
            self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        elif algorithm == "gradient_boosting":
            self.model = GradientBoostingClassifier(random_state=random_state)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=random_state)
            
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChurnClassifier":
        """Fits churn classification model."""
        self.feature_names = list(X.columns)
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Returns churn probability vector."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before calling predict_proba.")
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predicts binary churn label given threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)

    def assign_risk_tiers(self, X: pd.DataFrame, high_thresh: float = 0.7, med_thresh: float = 0.3) -> pd.Series:
        """Segments users into High, Medium, or Low churn risk tiers."""
        probs = self.predict_proba(X)
        tiers = pd.Series("Low Risk", index=X.index)
        tiers[probs >= med_thresh] = "Medium Risk"
        tiers[probs >= high_thresh] = "High Risk"
        return tiers

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluates churn model performance."""
        probs = self.predict_proba(X_test)
        preds = (probs >= 0.5).astype(int)
        
        auc = roc_auc_score(y_test, probs)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        
        return {
            "roc_auc": round(auc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }

    def get_feature_importances(self) -> pd.DataFrame:
        """Returns feature importances or coefficient weights."""
        if not self.is_fitted:
            raise ValueError("Model is not fitted.")
            
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_[0])
        else:
            importances = np.ones(len(self.feature_names)) / len(self.feature_names)
            
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": np.round(importances, 4)
        }).sort_values("importance", ascending=False).reset_index(drop=True)
