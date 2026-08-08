import pytest
import numpy as np
from growthml.bandits import LinUCBandit

def test_linucb_bandit():
    bandit = LinUCBandit(n_arms=3, d_features=3, alpha=0.5)
    arm, ucb_scores = bandit.select_arm([1.0, 0.0, 0.0])
    assert arm in [0, 1, 2]
    
    bandit.update(arm, [1.0, 0.0, 0.0], reward=1.0)
    
    df_sim = bandit.simulate_campaign_experiment(n_rounds=50)
    assert len(df_sim) == 50
    assert "conversion_rate_so_far" in df_sim.columns
