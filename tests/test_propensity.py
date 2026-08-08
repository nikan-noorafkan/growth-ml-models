import pytest
import pandas as pd
from growthml.data import generate_lead_dataset
from growthml.propensity import PropensityScorer

def test_propensity_scorer():
    df = generate_lead_dataset(n_leads=200)
    X = pd.get_dummies(df[["page_views", "pricing_page_visits", "webinar_attended", "email_opens", "company_size_tier"]], drop_first=True)
    y = df["converted"]
    
    scorer = PropensityScorer(algorithm="gradient_boosting")
    scorer.fit(X, y)
    
    scores = scorer.predict_propensity(X)
    assert len(scores) == 200
    assert (scores >= 0.0).all() and (scores <= 1.0).all()
    
    tiers = scorer.assign_propensity_tier(X)
    assert len(tiers) == 200
    
    actions = scorer.recommend_next_best_action(X)
    assert len(actions) == 200
    
    lift_table = scorer.compute_decile_lift_table(X, y)
    assert len(lift_table) == 10
    assert "lift" in lift_table.columns
