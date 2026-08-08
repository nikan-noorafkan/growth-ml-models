import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from growthml.data.generators import (
    generate_churn_dataset,
    generate_transaction_dataset,
    generate_lead_dataset,
    generate_mta_dataset,
    generate_uplift_dataset,
    generate_voc_feedback_dataset,
)
from growthml.churn import ChurnClassifier, build_rfm_features
from growthml.propensity import PropensityScorer
from growthml.ltv import CLVForecast
from growthml.segmentation import CustomerSegmenter
from growthml.recommendation import CollaborativeRecommender
from growthml.attribution_mmm import MTAEngine, MediaMixModel
from growthml.uplift import UpliftEstimator
from growthml.nlp import VoCAnalyzer
from growthml.bandits import LinUCBandit

st.set_page_config(page_title="Growth ML Models Hub", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .main-title { font-size: 2.5rem; font-weight: 700; color: #1E88E5; }
    .sub-title { font-size: 1.2rem; color: #555; margin-bottom: 20px; }
    .stMetric { background-color: #f8f9fa; padding: 10px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📈 Growth ML Models Hub</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Production-grade predictive growth, causal inference, attribution, recommendations, and bandits</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🎯 Churn & Survival",
    "⚡ Lead Propensity",
    "💎 LTV Prediction",
    "🧩 Segmentation",
    "🔀 Multi-Touch Attribution",
    "🧪 Uplift Modeling",
    "🗣️ Voice of Customer NLP"
])

# Tab 1: Churn
with tab1:
    st.header("Churn Prediction & Risk Tiering")
    if st.button("Generate Synthetic Churn Dataset"):
        df_churn = generate_churn_dataset(n_users=500)
        st.session_state["df_churn"] = df_churn
        
    if "df_churn" in st.session_state:
        df_churn = st.session_state["df_churn"]
        st.dataframe(df_churn.head())
        
        feature_cols = ["tenure_days", "sessions_last_30d", "support_tickets_30d", "monthly_spend", "days_since_last_login", "feature_adoption_score"]
        X = df_churn[feature_cols]
        y = df_churn["churned"]
        
        clf = ChurnClassifier(algorithm="random_forest")
        clf.fit(X, y)
        eval_res = clf.evaluate(X, y)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("ROC-AUC", eval_res["roc_auc"])
        col2.metric("Precision", eval_res["precision"])
        col3.metric("Recall", eval_res["recall"])
        
        st.subheader("Feature Importances")
        st.bar_chart(clf.get_feature_importances().set_index("feature"))

# Tab 2: Propensity
with tab2:
    st.header("Lead Conversion & Propensity Scoring")
    if st.button("Generate Lead Dataset"):
        st.session_state["df_lead"] = generate_lead_dataset(n_leads=600)
        
    if "df_lead" in st.session_state:
        df_lead = st.session_state["df_lead"]
        st.dataframe(df_lead.head())
        
        X_lead = pd.get_dummies(df_lead[["page_views", "pricing_page_visits", "webinar_attended", "email_opens", "company_size_tier"]], drop_first=True)
        y_lead = df_lead["converted"]
        
        scorer = PropensityScorer()
        scorer.fit(X_lead, y_lead)
        
        st.subheader("Decile Lift Analysis")
        decile_tbl = scorer.compute_decile_lift_table(X_lead, y_lead)
        st.dataframe(decile_tbl)

# Tab 3: LTV
with tab3:
    st.header("Customer Lifetime Value (LTV/CLV)")
    if st.button("Generate Transaction Dataset"):
        st.session_state["df_tx"] = generate_transaction_dataset(n_customers=200, n_transactions=1200)
        
    if "df_tx" in st.session_state:
        df_tx = st.session_state["df_tx"]
        st.dataframe(df_tx.head())
        
        rfm_df = build_rfm_features(df_tx, user_col="customer_id", date_col="transaction_date", amount_col="monetary_value")
        rfm_summary = rfm_df.rename(columns={"frequency": "frequency", "recency_days": "recency", "tenure_days": "T", "monetary_avg": "monetary_value"})
        rfm_summary["T"] = rfm_summary["recency"] + 10
        
        clv_model = CLVForecast()
        clv_model.fit_rfm_summary(rfm_summary)
        clv_res = clv_model.predict_clv(rfm_summary, time_months=12)
        
        st.subheader("12-Month LTV Predictions & Tiers")
        st.dataframe(clv_res[["customer_id", "frequency", "recency", "predicted_clv", "ltv_tier"]].head())

# Tab 4: Segmentation
with tab4:
    st.header("Customer Behavioral Segmentation")
    if "df_churn" in st.session_state:
        df_seg = st.session_state["df_churn"][["tenure_days", "sessions_last_30d", "monthly_spend"]]
        segmenter = CustomerSegmenter(n_clusters=3)
        labels, pca_df = segmenter.fit_predict(df_seg)
        
        st.subheader("PCA 2D Cluster Projection")
        st.scatter_chart(pca_df, x="pca_x", y="pca_y", color="cluster")

# Tab 5: Attribution
with tab5:
    st.header("Multi-Touch Attribution & Markov Chains")
    if st.button("Generate Journey Dataset"):
        st.session_state["df_mta"] = generate_mta_dataset(n_journeys=500)
        
    if "df_mta" in st.session_state:
        df_mta = st.session_state["df_mta"]
        st.dataframe(df_mta.head())
        
        mta = MTAEngine()
        h_res = mta.fit_heuristic_models(df_mta)
        m_res = mta.fit_markov_chain(df_mta)
        
        st.subheader("Heuristic Channel Attribution ($ Revenue)")
        st.dataframe(h_res)
        st.subheader("Markov Chain Channel Removal Effects (%)")
        st.dataframe(m_res)

# Tab 6: Uplift
with tab6:
    st.header("CATE Uplift Modeling & Qini Evaluation")
    if st.button("Generate Uplift Dataset"):
        st.session_state["df_uplift"] = generate_uplift_dataset(n_users=800)
        
    if "df_uplift" in st.session_state:
        df_upl = st.session_state["df_uplift"]
        st.dataframe(df_upl.head())
        
        X_u = df_upl[["feature_engagement", "feature_recency"]]
        w_u = df_upl["treatment"]
        y_u = df_upl["converted"]
        
        upl_model = UpliftEstimator(learner_type="t_learner")
        upl_model.fit(X_u, w_u, y_u)
        qini_score, qini_df = upl_model.evaluate_qini(X_u, w_u, y_u)
        
        st.metric("Qini Score", qini_score)
        st.line_chart(qini_df["qini_value"])

# Tab 7: NLP VoC
with tab7:
    st.header("Voice of Customer Feedback Sentiment & Topics")
    if st.button("Generate Feedback Dataset"):
        st.session_state["df_voc"] = generate_voc_feedback_dataset(n_samples=100)
        
    if "df_voc" in st.session_state:
        df_voc = st.session_state["df_voc"]
        voc = VoCAnalyzer(n_topics=3)
        res_voc = voc.predict_sentiment(df_voc["comment_text"])
        topics = voc.extract_topics(df_voc["comment_text"])
        
        st.subheader("Predicted Sentiment Labels")
        st.dataframe(res_voc.head())
        st.subheader("Extracted Friction Topics (LDA)")
        st.json(topics)
