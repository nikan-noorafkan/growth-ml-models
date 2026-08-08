import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict

class CollaborativeRecommender:
    """Item-Item Similarity & Matrix Factorization (SVD) Recommender for Product/Feature recommendations."""
    
    def __init__(self, n_components: int = 5, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.user_item_matrix = None
        self.item_similarity_df = None
        self.reconstructed_matrix = None

    def fit(self, df_interactions: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id", rating_col: str = "interaction_count") -> "CollaborativeRecommender":
        """Fits matrix factorization and item similarity matrix from user interaction logs."""
        self.user_item_matrix = df_interactions.pivot_table(index=user_col, columns=item_col, values=rating_col, fill_value=0)
        
        # Item-Item Cosine Similarity
        similarity = cosine_similarity(self.user_item_matrix.T)
        self.item_similarity_df = pd.DataFrame(similarity, index=self.user_item_matrix.columns, columns=self.user_item_matrix.columns)
        
        # SVD Matrix Factorization
        n_comp = min(self.n_components, min(self.user_item_matrix.shape) - 1)
        if n_comp > 0:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            user_factors = self.svd.fit_transform(self.user_item_matrix)
            item_factors = self.svd.components_
            reconstructed = np.dot(user_factors, item_factors)
            self.reconstructed_matrix = pd.DataFrame(reconstructed, index=self.user_item_matrix.index, columns=self.user_item_matrix.columns)
        return self

    def recommend_for_user(self, user_id: str, top_n: int = 3) -> List[Dict[str, float]]:
        """Recommends top-N unconsumed items for a given user."""
        if self.user_item_matrix is None or user_id not in self.user_item_matrix.index:
            return []
            
        user_vector = self.user_item_matrix.loc[user_id]
        unseen_items = user_vector[user_vector == 0].index
        
        if self.reconstructed_matrix is not None:
            predicted_scores = self.reconstructed_matrix.loc[user_id, unseen_items]
        else:
            predicted_scores = pd.Series(0.0, index=unseen_items)
            
        top_items = predicted_scores.sort_values(ascending=False).head(top_n)
        return [{"item_id": item, "predicted_score": round(float(score), 4)} for item, score in top_items.items()]
