import pytest
import pandas as pd
from growthml.data import generate_churn_dataset
from growthml.segmentation import CustomerSegmenter

def test_customer_segmenter():
    df = generate_churn_dataset(n_users=150)
    X = df[["tenure_days", "sessions_last_30d", "monthly_spend"]]
    
    segmenter = CustomerSegmenter(algorithm="kmeans", n_clusters=3)
    scores = segmenter.find_optimal_clusters(X, max_k=4)
    assert 2 in scores and 3 in scores
    
    labels, pca_df = segmenter.fit_predict(X)
    assert len(labels) == 150
    assert "pca_x" in pca_df.columns and "pca_y" in pca_df.columns
    
    profiles = segmenter.get_cluster_profiles(X, labels)
    assert len(profiles) == 3
