import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

class LinUCBandit:
    """LinUCB (Linear Upper Confidence Bound) Contextual Bandit Engine for dynamic offer/pricing selection."""
    
    def __init__(self, n_arms: int = 3, d_features: int = 3, alpha: float = 0.5):
        self.n_arms = n_arms
        self.d = d_features
        self.alpha = alpha
        
        # Initialize ridge matrices per arm
        self.A = [np.identity(d_features) for _ in range(n_arms)]
        self.b = [np.zeros((d_features, 1)) for _ in range(n_arms)]

    def select_arm(self, context_vector: np.ndarray) -> Tuple[int, np.ndarray]:
        """Selects optimal arm (offer/tier) maximizing Upper Confidence Bound given context vector x."""
        x = np.array(context_vector).reshape(-1, 1)
        p = np.zeros(self.n_arms)
        
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]
            
            # UCB score = mean estimate + exploration bonus
            mean_est = float((theta_a.T @ x).item())
            var_est = float((x.T @ A_inv @ x).item())
            p[a] = mean_est + self.alpha * np.sqrt(max(0.0, var_est))
            
        selected_arm = int(np.argmax(p))
        return selected_arm, p

    def update(self, arm: int, context_vector: np.ndarray, reward: float):
        """Updates bandit state with observed reward (conversion/revenue) for chosen arm."""
        x = np.array(context_vector).reshape(-1, 1)
        self.A[arm] += x @ x.T
        self.b[arm] += reward * x

    def simulate_campaign_experiment(self, n_rounds: int = 200, random_state: int = 42) -> pd.DataFrame:
        """Simulates contextual bandit campaign execution over n_rounds."""
        np.random.seed(random_state)
        records = []
        cum_reward = 0.0
        
        for r in range(n_rounds):
            # User context vector (e.g., [is_desktop, is_high_intent, is_returning])
            x = np.random.binomial(1, 0.5, size=self.d)
            arm, ucb_scores = self.select_arm(x)
            
            # Ground truth reward distribution per arm
            true_p = 0.1 + 0.3 * (arm == np.argmax(x))
            reward = 1.0 if np.random.rand() < true_p else 0.0
            
            self.update(arm, x, reward)
            cum_reward += reward
            
            records.append({
                "round": r + 1,
                "selected_arm": f"Offer_{arm + 1}",
                "reward": reward,
                "cumulative_reward": cum_reward,
                "conversion_rate_so_far": round(cum_reward / (r + 1), 4)
            })
            
        return pd.DataFrame(records)
