import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_churn_dataset(n_users: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic SaaS/Product churn dataset with RFM and engagement signals."""
    np.random.seed(random_state)
    user_ids = [f"USR-{10000 + i}" for i in range(n_users)]
    
    tenure_days = np.random.randint(10, 730, size=n_users)
    sessions_last_30d = np.random.poisson(lam=12, size=n_users)
    support_tickets_30d = np.random.poisson(lam=0.8, size=n_users)
    monthly_spend = np.round(np.random.gamma(shape=3.0, scale=25.0, size=n_users), 2)
    days_since_last_login = np.random.exponential(scale=7.0, size=n_users).astype(int)
    feature_adoption_score = np.random.uniform(0.1, 1.0, size=n_users)
    
    # Calculate latent churn probability based on realistic weights
    logit = (
        -1.5
        + 0.15 * days_since_last_login
        + 0.5 * support_tickets_30d
        - 0.08 * sessions_last_30d
        - 1.2 * feature_adoption_score
        - 0.001 * tenure_days
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (np.random.rand(n_users) < churn_prob).astype(int)
    
    df = pd.DataFrame({
        "user_id": user_ids,
        "tenure_days": tenure_days,
        "sessions_last_30d": sessions_last_30d,
        "support_tickets_30d": support_tickets_30d,
        "monthly_spend": monthly_spend,
        "days_since_last_login": days_since_last_login,
        "feature_adoption_score": np.round(feature_adoption_score, 3),
        "churned": churned,
    })
    return df

def generate_transaction_dataset(n_customers: int = 500, n_transactions: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic e-commerce transaction logs for CLV (BG/NBD) modeling."""
    np.random.seed(random_state)
    start_date = datetime(2025, 1, 1)
    
    customer_ids = [f"CUST-{1000 + i}" for i in range(n_customers)]
    records = []
    
    for _ in range(n_transactions):
        cust_id = np.random.choice(customer_ids)
        days_offset = np.random.randint(0, 365)
        tx_date = start_date + timedelta(days=int(days_offset))
        monetary_value = np.round(np.random.gamma(shape=2.5, scale=20.0), 2)
        records.append({"customer_id": cust_id, "transaction_date": tx_date, "monetary_value": monetary_value})
        
    df = pd.DataFrame(records).sort_values("transaction_date").reset_index(drop=True)
    return df

def generate_lead_dataset(n_leads: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic lead qualification dataset for conversion propensity."""
    np.random.seed(random_state)
    lead_ids = [f"LEAD-{20000 + i}" for i in range(n_leads)]
    
    page_views = np.random.poisson(lam=6, size=n_leads)
    pricing_page_visits = np.random.binomial(n=3, p=0.3, size=n_leads)
    webinar_attended = np.random.binomial(n=1, p=0.25, size=n_leads)
    email_opens = np.random.poisson(lam=4, size=n_leads)
    company_size_tier = np.random.choice(["1-10", "11-50", "51-200", "201+"], size=n_leads, p=[0.4, 0.3, 0.2, 0.1])
    
    tier_map = {"1-10": 0, "11-50": 0.5, "51-200": 1.0, "201+": 1.5}
    tier_score = np.array([tier_map[t] for t in company_size_tier])
    
    logit = (
        -2.2
        + 0.2 * page_views
        + 0.8 * pricing_page_visits
        + 1.2 * webinar_attended
        + 0.15 * email_opens
        + 0.6 * tier_score
    )
    conv_prob = 1.0 / (1.0 + np.exp(-logit))
    converted = (np.random.rand(n_leads) < conv_prob).astype(int)
    
    return pd.DataFrame({
        "lead_id": lead_ids,
        "page_views": page_views,
        "pricing_page_visits": pricing_page_visits,
        "webinar_attended": webinar_attended,
        "email_opens": email_opens,
        "company_size_tier": company_size_tier,
        "converted": converted,
    })

def generate_mta_dataset(n_journeys: int = 800, random_state: int = 42) -> pd.DataFrame:
    """Generates multi-touch attribution customer journey paths."""
    np.random.seed(random_state)
    channels = ["Paid Search", "Social Ads", "Email Marketing", "Direct", "Organic Search", "Affiliate"]
    
    records = []
    for i in range(n_journeys):
        user_id = f"JRN-{30000 + i}"
        n_touchpoints = np.random.randint(1, 5)
        path = np.random.choice(channels, size=n_touchpoints, replace=True).tolist()
        
        # Conversion probability increases with email and paid search touchpoints
        has_email = "Email Marketing" in path
        has_search = "Paid Search" in path
        conv_p = 0.15 + (0.2 if has_email else 0.0) + (0.25 if has_search else 0.0)
        converted = 1 if np.random.rand() < conv_p else 0
        revenue = np.round(np.random.gamma(5, 20), 2) if converted else 0.0
        
        records.append({
            "user_id": user_id,
            "journey_path": " > ".join(path),
            "converted": converted,
            "revenue": revenue,
        })
    return pd.DataFrame(records)

def generate_uplift_dataset(n_users: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic experimental treatment dataset for uplift modeling (ITE)."""
    np.random.seed(random_state)
    user_ids = [f"UPL-{40000 + i}" for i in range(n_users)]
    
    x1 = np.random.normal(0, 1, size=n_users)
    x2 = np.random.normal(0, 1, size=n_users)
    treatment = np.random.binomial(1, 0.5, size=n_users) # 1 = promo offer, 0 = control
    
    # Heterogeneous treatment effect: uplift is strongest for high x1
    base_prob = 1.0 / (1.0 + np.exp(-(-0.5 + 0.3 * x2)))
    true_uplift = 0.25 * (x1 > 0).astype(float)
    
    y_prob = np.clip(base_prob + treatment * true_uplift, 0.01, 0.99)
    converted = (np.random.rand(n_users) < y_prob).astype(int)
    
    return pd.DataFrame({
        "user_id": user_ids,
        "feature_engagement": np.round(x1, 3),
        "feature_recency": np.round(x2, 3),
        "treatment": treatment,
        "converted": converted,
    })

def generate_voc_feedback_dataset(n_samples: int = 300, random_state: int = 42) -> pd.DataFrame:
    """Generates synthetic voice-of-customer feedback comments for NLP sentiment/topic modeling."""
    np.random.seed(random_state)
    positive_comments = [
        "Love the new analytics dashboard, super easy to track conversions!",
        "Excellent support team! Resolved my billing question in 5 minutes.",
        "The automated email triggers saved our marketing team 10 hours a week.",
        "Great user interface, intuitive navigation and fast loading speed.",
        "Best growth platform we have used so far. Highly recommend!",
    ]
    negative_comments = [
        "The software crashes frequently during CSV exports. Very frustrating.",
        "Pricing is way too expensive for small startups. Unhappy with support.",
        "Confusing documentation and missing tutorial videos for advanced setup.",
        "Terrible customer service, took 3 days to answer my ticket.",
        "Integration with our CRM keeps disconnecting repeatedly.",
    ]
    
    records = []
    for i in range(n_samples):
        if np.random.rand() > 0.4:
            text = np.random.choice(positive_comments)
            sentiment_label = "positive"
        else:
            text = np.random.choice(negative_comments)
            sentiment_label = "negative"
        records.append({"feedback_id": f"FB-{i+1}", "comment_text": text, "true_sentiment": sentiment_label})
        
    return pd.DataFrame(records)

def generate_bandit_context_dataset(n_rounds: int = 500, n_arms: int = 3, random_state: int = 42) -> pd.DataFrame:
    """Generates contextual bandit simulation interaction logs."""
    np.random.seed(random_state)
    records = []
    
    for r in range(n_rounds):
        user_segment = np.random.choice(["budget", "mid_market", "enterprise"])
        context_vector = [
            1.0 if user_segment == "budget" else 0.0,
            1.0 if user_segment == "mid_market" else 0.0,
            1.0 if user_segment == "enterprise" else 0.0,
        ]
        records.append({
            "round": r + 1,
            "user_segment": user_segment,
            "context_vector": context_vector,
        })
    return pd.DataFrame(records)
