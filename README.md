# 📈 Growth ML Models Hub (`growth-ml-models`)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![pytest](https://img.shields.io/badge/tests-passing-brightgreen.svg)](https://docs.pytest.org/)

**Growth ML Models Hub (`growthml`)** is a production-grade, open-source Python framework that unifies core predictive growth models, causal inference (uplift), multi-touch attribution, Bayesian Media Mix Modeling (MMM), behavioral segmentation, product recommenders, feedback NLP, and contextual multi-armed bandits into a clean, product-agnostic library.

---

## 🌟 Why GrowthML?

Growth teams in modern SaaS, E-Commerce, PLG, and Marketplaces face fragmented toolings: churn models are built in isolated scripts, uplift modeling is left to research papers, attribution sits in disparate R packages, and recommendation systems require custom infrastructure. 

`growthml` solves this by offering **batteries-included algorithms**, **interactive web app dashboards**, **CLI tools**, **synthetic benchmark datasets**, and **step-by-step educational notebooks**.

---

## 🗺️ Growth Model Mapping Table

| Growth Task | Model Family | Algorithms | Core Module | Output |
| :--- | :--- | :--- | :--- | :--- |
| **Churn Prediction** | Classification & Survival | Random Forest, GBM, Kaplan-Meier | `growthml.churn` | Churn probabilities & risk tiers |
| **Lead Propensity** | Lead Qualification | Gradient Boosting, Decile Lift | `growthml.propensity` | Propensity score & next-best-action |
| **LTV Prediction** | Probabilistic CLV | BG/NBD + Gamma-Gamma | `growthml.ltv` | Discounted horizon LTV & VIP tiers |
| **Segmentation** | Unsupervised | K-Means, GMM, Silhouette, PCA | `growthml.segmentation` | Persona profiles & 2D clusters |
| **Recommendations** | Matrix Factorization / GNN | SVD, Cosine Similarity, Node2Vec | `growthml.recommendation` | Top-N product/feature suggestions |
| **Multi-Touch Attribution**| Path Attribution | Heuristic, Markov Chain Removal | `growthml.attribution_mmm` | Channel revenue attribution & ROI |
| **Media Mix Modeling** | Bayesian Regression | Geometric Adstock, Hill Saturation | `growthml.attribution_mmm` | Channel ROI curves & spend elasticities |
| **Uplift Modeling** | CATE / Causal ML | S-Learner, T-Learner, Qini Curve | `growthml.uplift` | Individual Treatment Effect (ITE) & Qini |
| **Bandit Experimentation**| Contextual Bandits | LinUCB | `growthml.bandits` | Dynamic offer allocation & regret |
| **Feedback NLP** | Text Mining / VoC | TF-IDF, Naive Bayes, LDA Topics | `growthml.nlp` | Sentiment scores & friction topics |

---

## 🚀 Quickstart Guide

### Installation

```bash
# Clone repository
git clone https://github.com/your-username/growth-ml-models.git
cd growth-ml-models

# Install dependencies and growthml package in editable mode
pip install -e .
```

### Python API Example

```python
from growthml.data import generate_churn_dataset, generate_lead_dataset
from growthml.churn import ChurnClassifier
from growthml.propensity import PropensityScorer

# 1. Churn Prediction
df_churn = generate_churn_dataset(n_users=1000)
X = df_churn[["tenure_days", "sessions_last_30d", "support_tickets_30d", "monthly_spend", "days_since_last_login", "feature_adoption_score"]]
y = df_churn["churned"]

clf = ChurnClassifier(algorithm="random_forest")
clf.fit(X, y)
print("Churn ROC-AUC:", clf.evaluate(X, y)["roc_auc"])
df_churn["risk_tier"] = clf.assign_risk_tiers(X)

# 2. Lead Conversion Propensity
df_lead = generate_lead_dataset(n_leads=800)
X_lead = pd.get_dummies(df_lead[["page_views", "pricing_page_visits", "webinar_attended", "email_opens", "company_size_tier"]], drop_first=True)
y_lead = df_lead["converted"]

scorer = PropensityScorer()
scorer.fit(X_lead, y_lead)
lift_table = scorer.compute_decile_lift_table(X_lead, y_lead)
print(lift_table)
```

---

## 💻 CLI Commands

```bash
# 1. Generate benchmark datasets
growthml generate-data --type churn --out churn_benchmark.csv

# 2. Train model via CLI
growthml train --model churn --data churn_benchmark.csv --target churned
```

---

## 📊 Interactive Web Dashboard (Streamlit)

Launch the interactive Growth ML Hub web app to upload custom CSVs, train models, visualize Qini/ROC curves, and export customer risk tiers:

```bash
streamlit run growthml/app/dashboard.py
```

---

## 📚 Step-by-Step Educational Notebooks

Check out the `notebooks/` directory for 9 comprehensive Jupyter walkthroughs:
1. `notebooks/01_churn_prediction_survival.ipynb`
2. `notebooks/02_lead_conversion_propensity.ipynb`
3. `notebooks/03_ltv_btyd_gamma_gamma.ipynb`
4. `notebooks/04_customer_segmentation_rfm.ipynb`
5. `notebooks/05_product_recommendation_cf.ipynb`
6. `notebooks/06_multi_touch_attribution_markov.ipynb`
7. `notebooks/07_uplift_modeling_qini_eval.ipynb`
8. `notebooks/08_nlp_feedback_sentiment_topics.ipynb`
9. `notebooks/09_contextual_bandits_pricing.ipynb`

---

## 🧪 Running Unit Tests

```bash
pytest tests/
```

---

## 📄 License

This repository is distributed under the MIT License. See `LICENSE` for details.
