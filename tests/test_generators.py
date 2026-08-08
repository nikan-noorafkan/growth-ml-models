import pytest
from growthml.data import (
    generate_churn_dataset,
    generate_transaction_dataset,
    generate_lead_dataset,
    generate_mta_dataset,
    generate_uplift_dataset,
    generate_voc_feedback_dataset,
    generate_bandit_context_dataset,
)

def test_all_generators():
    df_churn = generate_churn_dataset(n_users=50)
    assert len(df_churn) == 50
    
    df_tx = generate_transaction_dataset(n_customers=20, n_transactions=100)
    assert len(df_tx) == 100
    
    df_lead = generate_lead_dataset(n_leads=40)
    assert len(df_lead) == 40
    
    df_mta = generate_mta_dataset(n_journeys=30)
    assert len(df_mta) == 30
    
    df_upl = generate_uplift_dataset(n_users=30)
    assert len(df_upl) == 30
    
    df_voc = generate_voc_feedback_dataset(n_samples=20)
    assert len(df_voc) == 20
    
    df_bandit = generate_bandit_context_dataset(n_rounds=15)
    assert len(df_bandit) == 15
