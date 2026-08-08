import pytest
import pandas as pd
from growthml.data import generate_uplift_dataset
from growthml.uplift import UpliftEstimator

def test_uplift_estimator():
    df_upl = generate_uplift_dataset(n_users=200)
    X = df_upl[["feature_engagement", "feature_recency"]]
    w = df_upl["treatment"]
    y = df_upl["converted"]
    
    upl = UpliftEstimator(learner_type="t_learner")
    upl.fit(X, w, y)
    
    scores = upl.predict_uplift(X)
    assert len(scores) == 200
    
    qini_score, qini_df = upl.evaluate_qini(X, w, y)
    assert isinstance(qini_score, float)
    assert "qini_value" in qini_df.columns
