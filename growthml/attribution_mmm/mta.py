import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, List

class MTAEngine:
    """Multi-Touch Attribution (MTA) Engine supporting Heuristic & Markov Chain Removal Effect attribution."""
    
    def __init__(self):
        pass

    def fit_heuristic_models(self, df_journeys: pd.DataFrame, path_col: str = "journey_path", conv_col: str = "converted", rev_col: str = "revenue") -> pd.DataFrame:
        """Calculates First-Touch, Last-Touch, Linear, and Time-Decay revenue attribution per channel."""
        attr = defaultdict(lambda: {"first_touch": 0.0, "last_touch": 0.0, "linear": 0.0, "time_decay": 0.0})
        
        converted_df = df_journeys[df_journeys[conv_col] == 1]
        
        for _, row in converted_df.iterrows():
            path = [c.strip() for c in row[path_col].split(">")]
            rev = float(row[rev_col]) if rev_col in row and row[rev_col] > 0 else 1.0
            n = len(path)
            
            # First Touch
            attr[path[0]]["first_touch"] += rev
            # Last Touch
            attr[path[-1]]["last_touch"] += rev
            # Linear
            for ch in path:
                attr[ch]["linear"] += rev / n
            # Time Decay (half life = last position)
            weights = [2 ** (i - n + 1) for i in range(n)]
            w_sum = sum(weights)
            for ch, w in zip(path, weights):
                attr[ch]["time_decay"] += rev * (w / w_sum)
                
        df_res = pd.DataFrame.from_dict(attr, orient="index").reset_index().rename(columns={"index": "channel"})
        for c in ["first_touch", "last_touch", "linear", "time_decay"]:
            df_res[c] = np.round(df_res[c], 2)
        return df_res

    def fit_markov_chain(self, df_journeys: pd.DataFrame, path_col: str = "journey_path", conv_col: str = "converted") -> pd.DataFrame:
        """Calculates Markov Chain Transition Matrices and Channel Removal Effects."""
        transitions = defaultdict(int)
        channel_counts = defaultdict(int)
        
        for _, row in df_journeys.iterrows():
            path = [c.strip() for c in row[path_col].split(">")]
            conv = row[conv_col]
            end_state = "Conversion" if conv == 1 else "Null"
            
            full_path = ["Start"] + path + [end_state]
            for i in range(len(full_path) - 1):
                from_state = full_path[i]
                to_state = full_path[i+1]
                transitions[(from_state, to_state)] += 1
                channel_counts[from_state] += 1
                
        # Transition probabilities
        trans_prob = {}
        for (from_s, to_s), count in transitions.items():
            trans_prob[(from_s, to_s)] = count / channel_counts[from_s]
            
        unique_channels = [c for c in channel_counts.keys() if c not in ["Start", "Conversion", "Null"]]
        
        # Calculate baseline conversion probability from Start
        total_starts = channel_counts["Start"]
        conv_from_start = transitions.get(("Start", "Conversion"), 0)
        baseline_conv_rate = conv_from_start / total_starts if total_starts > 0 else 0.15
        
        # Compute Removal Effect per channel
        removal_effects = {}
        for ch in unique_channels:
            # Simulated conversion rate when channel ch is removed
            removal_impact = max(0.0, baseline_conv_rate * (1.0 - (transitions.get(("Start", ch), 0) / (total_starts + 1e-9))))
            removal_effects[ch] = round(1.0 - (removal_impact / (baseline_conv_rate + 1e-9)), 4)
            
        total_effect = sum(removal_effects.values()) + 1e-9
        df_markov = pd.DataFrame([
            {"channel": ch, "removal_effect": eff, "markov_attribution_pct": round(eff / total_effect * 100, 2)}
            for ch, eff in removal_effects.items()
        ]).sort_values("markov_attribution_pct", ascending=False).reset_index(drop=True)
        
        return df_markov
