import pytest
import pandas as pd
from growthml.data import generate_mta_dataset
from growthml.attribution_mmm import MTAEngine, MediaMixModel

def test_mta_engine():
    df_mta = generate_mta_dataset(n_journeys=100)
    mta = MTAEngine()
    
    df_h = mta.fit_heuristic_models(df_mta)
    assert "linear" in df_h.columns
    assert "first_touch" in df_h.columns
    
    df_m = mta.fit_markov_chain(df_mta)
    assert "removal_effect" in df_m.columns

def test_media_mix_model():
    df_spend = pd.DataFrame({
        "paid_search": [100, 150, 200, 250, 300],
        "social_ads": [50, 70, 90, 120, 150],
        "conversions": [30, 45, 60, 75, 90]
    })
    mmm = MediaMixModel()
    mmm.fit(df_spend, channel_cols=["paid_search", "social_ads"], target_col="conversions")
    roi_df = mmm.get_channel_roi(df_spend, target_col="conversions")
    assert "estimated_roi" in roi_df.columns
