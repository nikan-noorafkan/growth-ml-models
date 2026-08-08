import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any

class GraphRecommenderTemplate:
    """Bipartite User-Item Graph Recommendation Engine Template."""
    
    def __init__(self, embedding_dim: int = 16):
        self.embedding_dim = embedding_dim
        self.user_nodes = []
        self.item_nodes = []
        self.edge_index = []

    def build_graph(self, df_events: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> Dict[str, Any]:
        """Constructs bipartite graph adjacency representation from event interactions."""
        self.user_nodes = list(df_events[user_col].unique())
        self.item_nodes = list(df_events[item_col].unique())
        
        user_to_idx = {u: i for i, u in enumerate(self.user_nodes)}
        item_to_idx = {item: i for i, item in enumerate(self.item_nodes)}
        
        edges = []
        for _, row in df_events.iterrows():
            u_idx = user_to_idx[row[user_col]]
            i_idx = item_to_idx[row[item_col]]
            edges.append((u_idx, i_idx))
            
        self.edge_index = np.array(edges).T
        
        return {
            "num_users": len(self.user_nodes),
            "num_items": len(self.item_nodes),
            "num_edges": len(edges),
            "edge_index_shape": self.edge_index.shape,
        }

    def simulate_node2vec_embeddings(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Simulates Graph Embedding vectors (Node2Vec style) for users and items."""
        np.random.seed(random_state)
        user_emb = np.random.normal(0, 0.1, size=(len(self.user_nodes), self.embedding_dim))
        item_emb = np.random.normal(0, 0.1, size=(len(self.item_nodes), self.embedding_dim))
        
        df_user_emb = pd.DataFrame(user_emb, index=self.user_nodes)
        df_item_emb = pd.DataFrame(item_emb, index=self.item_nodes)
        return df_user_emb, df_item_emb
