import pytest
import pandas as pd
from growthml.data import generate_voc_feedback_dataset
from growthml.nlp import VoCAnalyzer

def test_voc_analyzer():
    df_voc = generate_voc_feedback_dataset(n_samples=30)
    voc = VoCAnalyzer(n_topics=2)
    
    sent_df = voc.predict_sentiment(df_voc["comment_text"])
    assert "predicted_sentiment" in sent_df.columns
    assert len(sent_df) == 30
    
    topics = voc.extract_topics(df_voc["comment_text"], top_words_per_topic=3)
    assert len(topics) == 2
