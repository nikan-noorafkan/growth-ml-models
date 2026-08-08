import pytest
import pandas as pd
from growthml.recommendation import CollaborativeRecommender, GraphRecommenderTemplate

def test_collaborative_recommender():
    df_events = pd.DataFrame([
        {"user_id": "U1", "item_id": "Item_A", "interaction_count": 4},
        {"user_id": "U1", "item_id": "Item_B", "interaction_count": 2},
        {"user_id": "U2", "item_id": "Item_A", "interaction_count": 1},
        {"user_id": "U2", "item_id": "Item_C", "interaction_count": 5},
    ])
    
    rec = CollaborativeRecommender(n_components=2)
    rec.fit(df_events)
    recs = rec.recommend_for_user("U1", top_n=2)
    assert isinstance(recs, list)

def test_graph_recommender_template():
    df_events = pd.DataFrame([
        {"user_id": "U1", "item_id": "Item_A"},
        {"user_id": "U2", "item_id": "Item_B"},
    ])
    gnn = GraphRecommenderTemplate(embedding_dim=4)
    meta = gnn.build_graph(df_events)
    assert meta["num_users"] == 2
    assert meta["num_items"] == 2
    user_emb, item_emb = gnn.simulate_node2vec_embeddings()
    assert user_emb.shape == (2, 4)
