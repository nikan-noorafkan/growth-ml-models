import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from typing import Dict, Tuple, Optional

class CustomerSegmenter:
    """Unsupervised Customer Behavioral Segmentation with K-Means / GMM and PCA projection."""
    
    def __init__(self, algorithm: str = "kmeans", n_clusters: int = 3, random_state: int = 42):
        self.algorithm = algorithm
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2, random_state=random_state)
        
        if algorithm == "gmm":
            self.model = GaussianMixture(n_components=n_clusters, random_state=random_state)
        else:
            self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            
        self.is_fitted = False
        self.feature_names = []

    def fit_predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """Scales features, fits clustering model, and returns cluster labels + PCA 2D coords."""
        self.feature_names = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)
        
        if self.algorithm == "gmm":
            labels = self.model.fit_predict(X_scaled)
        else:
            labels = self.model.fit_predict(X_scaled)
            
        pca_coords = self.pca.fit_transform(X_scaled)
        pca_df = pd.DataFrame(pca_coords, columns=["pca_x", "pca_y"], index=X.index)
        pca_df["cluster"] = labels
        
        self.is_fitted = True
        return labels, pca_df

    def find_optimal_clusters(self, X: pd.DataFrame, max_k: int = 6) -> Dict[int, float]:
        """Evaluates Silhouette scores for K from 2 to max_k to select optimal cluster count."""
        X_scaled = self.scaler.fit_transform(X)
        scores = {}
        
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            lbls = km.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, lbls)
            scores[k] = round(score, 4)
            
        return scores

    def get_cluster_profiles(self, X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        """Computes mean feature value per cluster for behavioral persona tagging."""
        df_merged = X.copy()
        df_merged["cluster"] = labels
        profile = df_merged.groupby("cluster").mean().round(2).reset_index()
        return profile
