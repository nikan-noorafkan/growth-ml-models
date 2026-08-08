import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.naive_bayes import MultinomialNB
from typing import Dict, List, Tuple

class VoCAnalyzer:
    """Voice of Customer (VoC) Feedback Sentiment & Topic Modeling Intelligence Engine."""
    
    def __init__(self, n_topics: int = 3, random_state: int = 42):
        self.n_topics = n_topics
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
        self.lda = LatentDirichletAllocation(n_components=n_topics, random_state=random_state)
        self.sentiment_model = MultinomialNB()
        self.is_fitted = False

    def fit_sentiment(self, texts: pd.Series, labels: pd.Series) -> "VoCAnalyzer":
        """Fits Naive Bayes TF-IDF Sentiment classifier."""
        X_vec = self.vectorizer.fit_transform(texts)
        self.sentiment_model.fit(X_vec, labels)
        self.is_fitted = True
        return self

    def predict_sentiment(self, texts: pd.Series) -> pd.DataFrame:
        """Predicts sentiment label and positive sentiment probability."""
        if not self.is_fitted:
            # Fallback rule-based sentiment if not trained
            res = []
            pos_words = {"love", "excellent", "great", "best", "intuitive", "easy", "saved"}
            neg_words = {"crash", "expensive", "unhappy", "terrible", "disconnect", "frustrating"}
            for t in texts:
                t_lower = str(t).lower()
                pos_count = sum(1 for w in pos_words if w in t_lower)
                neg_count = sum(1 for w in neg_words if w in t_lower)
                sent = "positive" if pos_count >= neg_count else "negative"
                prob = round(0.5 + 0.3 * (pos_count - neg_count), 2)
                prob = float(np.clip(prob, 0.05, 0.95))
                res.append({"comment": t, "predicted_sentiment": sent, "sentiment_score": prob})
            return pd.DataFrame(res)
            
        X_vec = self.vectorizer.transform(texts)
        probs = self.sentiment_model.predict_proba(X_vec)[:, 1]
        preds = self.sentiment_model.predict(X_vec)
        
        return pd.DataFrame({
            "comment": texts,
            "predicted_sentiment": preds,
            "positive_probability": np.round(probs, 4)
        })

    def extract_topics(self, texts: pd.Series, top_words_per_topic: int = 5) -> Dict[str, List[str]]:
        """Extracts key latent friction/feedback topics via LDA topic modeling."""
        X_vec = self.vectorizer.fit_transform(texts)
        self.lda.fit(X_vec)
        
        feature_names = self.vectorizer.get_feature_names_out()
        topics = {}
        for topic_idx, topic in enumerate(self.lda.components_):
            top_features_ind = topic.argsort()[:-top_words_per_topic - 1:-1]
            top_words = [feature_names[i] for i in top_features_ind]
            topics[f"Topic_{topic_idx + 1}"] = top_words
            
        return topics
