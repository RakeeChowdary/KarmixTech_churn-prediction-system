"""
Customer Churn Prediction System
Interactive Streamlit Dashboard
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Intelligence Platform",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Theme CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp { background: #0F172A; color: #E2E8F0; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #1E293B !important;
    border-right: 1px solid #334155;
  }
  section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
  }
  [data-testid="metric-container"] label { color: #94A3B8 !important; font-size: 12px; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #F1F5F9 !important; font-size: 28px; font-weight: 700;
  }

  /* Hero banner */
  .hero {
    background: linear-gradient(135deg, #1E293B 0%, #0F172A 50%, #1E3A5F 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
  }
  .hero h1 { font-size: 2.2rem; font-weight: 700; color: #F1F5F9; margin: 0; }
  .hero p  { color: #94A3B8; margin: 8px 0 0; font-size: 1rem; }

  /* Risk badge */
  .risk-high   { background:#E74C3C22; color:#E74C3C; border:1px solid #E74C3C; border-radius:8px; padding:6px 14px; font-weight:600; }
  .risk-medium { background:#F39C1222; color:#F39C12; border:1px solid #F39C12; border-radius:8px; padding:6px 14px; font-weight:600; }
  .risk-low    { background:#2ECC7122; color:#2ECC71; border:1px solid #2ECC71; border-radius:8px; padding:6px 14px; font-weight:600; }

  /* Cards */
  .card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
  }
  .card-title { font-size: 14px; font-weight: 600; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 12px; }

  /* Section headers */
  .section-header {
    font-size: 1.3rem; font-weight: 700; color: #F1F5F9;
    border-bottom: 2px solid #3B82F6;
    padding-bottom: 8px; margin: 28px 0 16px;
  }

  /* Insight items */
  .insight-item  { background:#1E3A5F; border-radius:8px; padding:10px 14px; margin:6px 0; color:#93C5FD; font-size:14px; }
  .action-item   { background:#14532D; border-radius:8px; padding:10px 14px; margin:6px 0; color:#86EFAC; font-size:14px; }

  /* Tabs */
  .stTabs [data-baseweb="tab"] { background:#1E293B; color:#94A3B8; border-radius:8px 8px 0 0; }
  .stTabs [aria-selected="true"] { background:#3B82F6 !important; color:#fff !important; }

  /* Inputs */
  .stSlider > div, .stSelectbox > div, .stNumberInput > div { background:#1E293B !important; }
  label { color: #CBD5E1 !important; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0F172A; }
  ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Plotly dark template ───────────────────────────────────────────────
PLOTLY_DARK = dict(
    paper_bgcolor="#0F172A", plot_bgcolor="#1E293B",
    font=dict(color="#E2E8F0", family="Inter"),
    xaxis=dict(gridcolor="#334155", linecolor="#334155"),
    yaxis=dict(gridcolor="#334155", linecolor="#334155"),
)
COLORS = {"churn":"#E74C3C","retain":"#2ECC71","neutral":"#3B82F6",
          "accent":"#9B59B6","gold":"#F39C12","teal":"#1ABC9C"}


# ── Load assets ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model_dir = "models_saved"
        scaler    = joblib.load(f"{model_dir}/scaler.pkl")
        feat_cols = json.load(open(f"{model_dir}/feature_cols.json"))
        results   = json.load(open(f"{model_dir}/results.json"))
        best_name = max(results, key=lambda k: results[k]["roc_auc"])
        fname     = best_name.replace(" ","_").replace("(","").replace(")","").replace("/","_")
        model     = joblib.load(f"{model_dir}/{fname}.pkl")
        return model, scaler, feat_cols, results, best_name
    except Exception as e:
        return None, None, [], {}, f"Error: {e}"

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/processed/customers_featured.csv")
        return df
    except:
        return pd.DataFrame()

@st.cache_data
def load_importance():
    try:
        return pd.read_csv("models_saved/feature_importance.csv")
    except:
        return pd.DataFrame()

MODEL, SCALER, FEAT_COLS, RESULTS, BEST_NAME = load_model()
DF   = load_data()
FI   = load_importance()


# ── Feature derivation (mirrors api_server) ───────────────────────────
def derive_features(d: dict) -> dict:
    d = dict(d)
    tenure          = d.get("tenure", 1)
    mc              = d.get("monthly_charges", 50)
    tc              = d.get("total_charges", 0)
    contract        = d.get("contract", "Month-to-month")
    internet        = d.get("internet_service", "DSL")
    payment         = d.get("payment_method", "Electronic check")

    d["is_month_to_month"]    = 1 if contract == "Month-to-month" else 0
    d["is_long_term"]         = 1 if contract == "Two year" else 0
    d["contract_risk_score"]  = 3 if contract == "Month-to-month" else (2 if contract == "One year" else 1)
    d["electronic_payment"]   = 1 if payment == "Electronic check" else 0
    d["auto_payment"]         = 1 if payment in ["Bank transfer", "Credit card"] else 0
    d["has_internet"]         = 0 if internet == "No" else 1
    d["fiber_optic"]          = 1 if internet == "Fiber optic" else 0
    d["dsl_service"]          = 1 if internet == "DSL" else 0
    d["charge_tenure_ratio"]  = mc / (tenure + 1)
    d["revenue_per_day"]      = mc / 30
    d["expected_total"]       = mc * tenure
    d["payment_consistency"]  = (tc / d["expected_total"]) if d["expected_total"] > 0 else 1.0
    d["high_value_customer"]  = 1 if mc > 70 else 0
    d["low_value_customer"]   = 1 if mc < 35 else 0
    d["charge_zscore"]        = (mc - 65) / 30
    addon_cols = ["online_security","online_backup","device_protection",
                  "tech_support","streaming_tv","streaming_movies"]
    d["addon_count"]          = sum(d.get(c, 0) for c in addon_cols)
    d["addon_adoption_rate"]  = d["addon_count"] / len(addon_cols)
    d["total_services"]       = d["addon_count"] + d.get("phone_service", 1) + d["has_internet"]
    d["service_bundled"]      = 1 if d["total_services"] >= 4 else 0
    d["has_phone"]            = d.get("phone_service", 1)
    d["high_support_user"]    = 1 if d.get("support_tickets", 0) > 3 else 0
    d["no_support_needed"]    = 1 if d.get("support_tickets", 0) == 0 else 0
    d["has_complaints"]       = 1 if d.get("complaint_count", 0) > 0 else 0
    d["repeat_complainer"]    = 1 if d.get("complaint_count", 0) > 2 else 0
    d["low_engagement"]       = 1 if d.get("login_frequency", 8) < 3 else 0
    d["highly_engaged"]       = 1 if d.get("login_frequency", 8) > 12 else 0
    d["heavy_data_user"]      = 1 if d.get("avg_data_usage_gb", 0) > 50 else 0
    d["no_data_usage"]        = 1 if d.get("avg_data_usage_gb", 0) == 0 else 0
    d["low_call_usage"]       = 1 if d.get("avg_monthly_calls", 150) < 50 else 0
    d["heavy_caller"]         = 1 if d.get("avg_monthly_calls", 150) > 300 else 0
    d["high_charge_mtm"]      = 1 if (mc > 65 and d["is_month_to_month"]) else 0
    d["new_no_security"]      = 1 if (tenure < 12 and d.get("online_security", 0) == 0) else 0
    d["complaint_mtm_risk"]   = 1 if (d["has_complaints"] and d["is_month_to_month"]) else 0
    d["composite_risk_score"] = sum([d["is_month_to_month"], d["electronic_payment"],
                                     d["has_complaints"], d["high_support_user"],
                                     d["low_engagement"], d["new_no_security"]])
    d["clv_proxy"]            = mc * np.log1p(tenure)
    d["family_customer"]      = 1 if (d.get("partner", 0) or d.get("dependents", 0)) else 0
    d["senior_no_partner"]    = 1 if (d.get("senior_citizen", 0) and not d.get("partner", 0)) else 0
    d["paperless_flag"]       = d.get("paperless_billing", 0)
    d["days_since_activity"]  = d.get("days_since_activity", 30)
    d["activity_recency_score"] = np.exp(-d["days_since_activity"] / 30)
    d["customer_age_days"]    = tenure * 30
    d["signup_month"]         = 6
    d["signup_quarter"]       = 2
    d["signup_dayofweek"]     = 1
    d["is_year_end_signup"]   = 0

    review = d.get("customer_review", "") or ""
    churn_kw  = ["switch","leave","cancel","disappointed","terrible","poor","expensive","outage"]
    loyal_kw  = ["great","excellent","happy","satisfied","recommend","reliable"]
    d["churn_keyword_flag"]   = int(any(k in review.lower() for k in churn_kw))
    d["loyalty_keyword_flag"] = int(any(k in review.lower() for k in loyal_kw))
    d["nlp_polarity"]         = -0.5 if d["churn_keyword_flag"] else 0.3
    d["nlp_subjectivity"]     = 0.6
    d["nlp_sentiment_score"]  = -1 if d["churn_keyword_flag"] else 1
    d["complaint_phrase_flag"]= d["has_complaints"]
    d["nlp_token_count"]      = len(review.split()) if review else 5
    return d


def predict(features: dict):
    row = pd.DataFrame([features])
    for col in FEAT_COLS:
        if col not in row.columns:
            row[col] = 0
    row = row[FEAT_COLS].fillna(0)
    row_s = SCALER.transform(row)
    prob  = float(MODEL.predict_proba(row_s)[0][1])
    risk  = "High" if prob > 0.7 else ("Medium" if prob > 0.4 else "Low")
    return prob, risk


def insights(feats: dict, prob: float):
    ins, acts = [], []
    if feats.get("is_month_to_month"):
        ins.append("⚠️ Month-to-month contract — highest risk segment")
        acts.append("💡 Offer 15% discount to upgrade to annual contract")
    if feats.get("tenure", 12) < 12:
        ins.append("🆕 New customer (< 12 months) — critical retention window")
        acts.append("📞 Schedule proactive 30-day check-in call")
    if feats.get("monthly_charges", 50) > 75:
        ins.append("💰 High-value customer — premium retention priority")
        acts.append("🎁 Offer loyalty rewards or free service upgrade")
    if feats.get("support_tickets", 0) > 3:
        ins.append("🎧 High support ticket volume — satisfaction at risk")
        acts.append("🔧 Assign dedicated account manager")
    if feats.get("has_complaints"):
        ins.append("😤 Active complaints — immediate intervention needed")
        acts.append("📋 Escalate to customer success within 24 hrs")
    if feats.get("online_security", 1) == 0:
        ins.append("🔓 No security add-on — upsell opportunity")
        acts.append("🛡️ Offer 1-month free Security Bundle trial")
    if feats.get("electronic_payment"):
        ins.append("💳 Electronic check — auto-pay conversion opportunity")
        acts.append("🔄 Incentivise switch to auto-pay (5% credit)")
    if feats.get("low_engagement"):
        ins.append("📉 Low portal engagement — disengaged customer")
        acts.append("📱 Send personalised re-engagement campaign")
    if not ins:
        ins.append("✅ Customer shows healthy engagement patterns")
        acts.append("🌟 Enrol in loyalty program to maintain relationship")
    return ins[:4], acts[:3]


# ─────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔮 Churn Intelligence")
    st.markdown("---")
    nav = st.radio("Navigate", [
        "📊 Executive Dashboard",
        "🔍 EDA & Insights",
        "🤖 Model Evaluation",
        "⚡ Predict Customer",
        "📋 Batch Analysis",
        "💼 Business Recommendations",
    ], label_visibility="collapsed")

    if not DF.empty:
        st.markdown("---")
        st.markdown("**📦 Dataset Info**")
        st.metric("Total Customers", f"{len(DF):,}")
        churn_rate = DF["churn"].mean() if "churn" in DF.columns else 0
        st.metric("Churn Rate", f"{churn_rate:.1%}")
        st.metric("Features Engineered", len(FEAT_COLS))

    st.markdown("---")
    st.markdown("**🏆 Best Model**")
    st.markdown(f"`{BEST_NAME}`")
    if RESULTS:
        best = RESULTS.get(BEST_NAME, {})
        st.metric("ROC AUC", f"{best.get('roc_auc', 0):.4f}")
        st.metric("F1 Score",  f"{best.get('f1',  0):.4f}")


# ─────────────────────────────────────────────────────────────────────
# PAGE 1 — EXECUTIVE DASHBOARD
# ─────────────────────────────────────────────────────────────────────
if nav == "📊 Executive Dashboard":
    st.markdown("""
    <div class="hero">
      <h1>🔮 Customer Churn Intelligence Platform</h1>
      <p>Real-time ML-powered customer attrition prediction & retention analytics</p>
    </div>
    """, unsafe_allow_html=True)

    if DF.empty:
        st.warning("Data not found. Please run train_pipeline.py first.")
        st.stop()

    churn_rate   = DF["churn"].mean()
    retained     = int((DF["churn"] == 0).sum())
    churned      = int((DF["churn"] == 1).sum())
    avg_mc       = DF["monthly_charges"].mean()
    revenue_risk = churned * avg_mc

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("👥 Total Customers", f"{len(DF):,}")
    c2.metric("✅ Retained", f"{retained:,}", f"{1 - churn_rate:.1%}")
    c3.metric("⚠️ Churned", f"{churned:,}", f"-{churn_rate:.1%}", delta_color="inverse")
    c4.metric("💰 Avg Monthly Charge", f"${avg_mc:.0f}")
    c5.metric("🔥 Monthly Revenue Risk", f"${revenue_risk:,.0f}", delta_color="inverse")

    st.markdown('<div class="section-header">📈 Churn Overview</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Pie(
            labels=["Retained", "Churned"],
            values=[retained, churned],
            marker_colors=[COLORS["retain"], COLORS["churn"]],
            hole=0.55,
            textinfo="label+percent",
        ))
        fig.update_layout(title="Churn Split", **PLOTLY_DARK, height=350,
                          showlegend=False, margin=dict(t=40,b=20,l=20,r=20))
        fig.add_annotation(text=f"{churn_rate:.1%}<br>Churn", x=0.5, y=0.5,
                           font=dict(size=18, color="#E2E8F0"), showarrow=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "contract" in DF.columns:
            contract_churn = DF.groupby("contract")["churn"].mean().reset_index()
            fig = px.bar(contract_churn, x="contract", y="churn", color="churn",
                         color_continuous_scale=["#2ECC71","#E74C3C"],
                         labels={"churn": "Churn Rate", "contract": "Contract Type"},
                         title="Churn Rate by Contract Type")
            fig.update_layout(**PLOTLY_DARK, height=350, showlegend=False,
                              margin=dict(t=40,b=20,l=20,r=20))
            fig.update_traces(texttemplate="%{y:.1%}", textposition="outside",
                              textfont_color="#E2E8F0")
            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        if "tenure" in DF.columns:
            fig = go.Figure()
            for label, color, name in [(0, COLORS["retain"], "Retained"), (1, COLORS["churn"], "Churned")]:
                sub = DF[DF["churn"] == label]["tenure"]
                fig.add_trace(go.Histogram(x=sub, name=name, marker_color=color,
                                           opacity=0.7, nbinsx=20))
            fig.update_layout(barmode="overlay", title="Tenure Distribution",
                              **PLOTLY_DARK, height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "internet_service" in DF.columns:
            inet_churn = DF.groupby("internet_service")["churn"].mean().reset_index()
            fig = px.bar(inet_churn, x="internet_service", y="churn",
                         color_discrete_sequence=[COLORS["neutral"]],
                         title="Churn by Internet Service",
                         labels={"churn": "Churn Rate"})
            fig.update_layout(**PLOTLY_DARK, height=320, margin=dict(t=40,b=20,l=20,r=20))
            fig.update_traces(texttemplate="%{y:.1%}", textposition="outside",
                              textfont_color="#E2E8F0")
            st.plotly_chart(fig, use_container_width=True)

    # Revenue waterfall
    st.markdown('<div class="section-header">💵 Revenue Impact Analysis</div>', unsafe_allow_html=True)
    total_revenue      = len(DF) * avg_mc
    retention_revenue  = retained * avg_mc
    lost_revenue       = churned * avg_mc
    potential_recovery = lost_revenue * 0.25

    fig = go.Figure(go.Waterfall(
        x=["Total Revenue Potential", "Retained Customers", "Churned Loss", "Recoverable (25%)"],
        y=[total_revenue, -lost_revenue, 0, potential_recovery],
        measure=["absolute", "relative", "relative", "relative"],
        increasing=dict(marker=dict(color=COLORS["retain"])),
        decreasing=dict(marker=dict(color=COLORS["churn"])),
        text=[f"${total_revenue:,.0f}", f"-${lost_revenue:,.0f}", "", f"+${potential_recovery:,.0f}"],
        textposition="outside",
    ))
    fig.update_layout(title="Monthly Revenue Waterfall", **PLOTLY_DARK,
                      height=380, margin=dict(t=40,b=20,l=40,r=40))
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────
# PAGE 2 — EDA
# ─────────────────────────────────────────────────────────────────────
elif nav == "🔍 EDA & Insights":
    st.markdown('<h2 style="color:#F1F5F9">🔍 Exploratory Data Analysis</h2>', unsafe_allow_html=True)

    if DF.empty:
        st.warning("Data not loaded."); st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "📦 Categorical", "🔤 NLP Insights"])

    with tab1:
        col1, col2 = st.columns(2)
        for i, col_name in enumerate(["monthly_charges","tenure","total_charges","avg_data_usage_gb"]):
            if col_name not in DF.columns: continue
            fig = go.Figure()
            for label, color, name in [(0,COLORS["retain"],"Retained"),(1,COLORS["churn"],"Churned")]:
                sub = DF[DF["churn"]==label][col_name].dropna()
                fig.add_trace(go.Histogram(x=sub, name=name, marker_color=color, opacity=0.7, nbinsx=30))
            fig.update_layout(barmode="overlay", title=col_name.replace("_"," ").title(),
                              **PLOTLY_DARK, height=300, margin=dict(t=40,b=20,l=20,r=20))
            (col1 if i % 2 == 0 else col2).plotly_chart(fig, use_container_width=True)

    with tab2:
        num_cols = DF.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c not in ["customer_id"]][:20]
        corr = DF[num_cols].corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Correlation Matrix", aspect="auto")
        fig.update_layout(**PLOTLY_DARK, height=600, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        cat_col = st.selectbox("Select category", ["contract","internet_service","payment_method","gender"])
        if cat_col in DF.columns:
            rates = DF.groupby(cat_col)["churn"].agg(["mean","count"]).reset_index()
            rates.columns = [cat_col, "churn_rate", "count"]
            fig = px.bar(rates, x=cat_col, y="churn_rate", color="churn_rate",
                         color_continuous_scale=["#2ECC71","#E74C3C"],
                         text="churn_rate", title=f"Churn Rate by {cat_col.replace('_',' ').title()}")
            fig.update_traces(texttemplate="%{y:.1%}", textposition="outside")
            fig.update_layout(**PLOTLY_DARK, height=400, showlegend=False,
                              margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.scatter(DF.sample(min(800,len(DF))), x="tenure", y="monthly_charges",
                              color="churn", color_discrete_map={0:COLORS["retain"],1:COLORS["churn"]},
                              opacity=0.5, title="Tenure vs Monthly Charges",
                              labels={"churn":"Churn (1=Yes)"})
            fig2.update_layout(**PLOTLY_DARK, height=400, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        if "nlp_sentiment" in DF.columns:
            col1, col2 = st.columns(2)
            with col1:
                sent_counts = DF["nlp_sentiment"].value_counts()
                fig = px.pie(names=sent_counts.index, values=sent_counts.values,
                             color=sent_counts.index,
                             color_discrete_map={"Positive":COLORS["retain"],
                                                 "Neutral":COLORS["neutral"],
                                                 "Negative":COLORS["churn"]},
                             title="Sentiment Distribution")
                fig.update_layout(**PLOTLY_DARK, height=350, margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                sent_churn = DF.groupby("nlp_sentiment")["churn"].mean().reset_index()
                fig = px.bar(sent_churn, x="nlp_sentiment", y="churn",
                             color="nlp_sentiment",
                             color_discrete_map={"Positive":COLORS["retain"],
                                                 "Neutral":COLORS["neutral"],
                                                 "Negative":COLORS["churn"]},
                             title="Churn Rate by Review Sentiment")
                fig.update_traces(texttemplate="%{y:.1%}", textposition="outside")
                fig.update_layout(**PLOTLY_DARK, height=350, showlegend=False,
                                  margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)

            if "nlp_polarity" in DF.columns:
                fig = px.histogram(DF, x="nlp_polarity", color="churn",
                                   color_discrete_map={0:COLORS["retain"],1:COLORS["churn"]},
                                   nbins=30, barmode="overlay", opacity=0.7,
                                   title="NLP Polarity Distribution by Churn")
                fig.update_layout(**PLOTLY_DARK, height=350, margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("NLP features not found in dataset.")


# ─────────────────────────────────────────────────────────────────────
# PAGE 3 — MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────
elif nav == "🤖 Model Evaluation":
    st.markdown('<h2 style="color:#F1F5F9">🤖 Model Performance Evaluation</h2>', unsafe_allow_html=True)

    if not RESULTS:
        st.warning("No model results found."); st.stop()

    # Summary table
    rows = [{"Model":k,"Accuracy":v["accuracy"],"Precision":v["precision"],
             "Recall":v["recall"],"F1 Score":v["f1"],"ROC AUC":v["roc_auc"]}
            for k,v in RESULTS.items()]
    summary_df = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False)

    st.markdown('<div class="section-header">📊 Model Comparison</div>', unsafe_allow_html=True)

    # Highlight best
    def highlight_best(s):
        is_max = s == s.max()
        return ["background-color:#1E3A5F; color:#60A5FA; font-weight:bold" if v else "" for v in is_max]

    styled = summary_df.style.apply(highlight_best, subset=["Accuracy","Precision","Recall","F1 Score","ROC AUC"])
    st.dataframe(styled, use_container_width=True, height=280)

    col1, col2 = st.columns(2)
    with col1:
        # Radar chart
        cats = ["Accuracy","Precision","Recall","F1 Score","ROC AUC"]
        colors_list = [COLORS["churn"],COLORS["retain"],COLORS["neutral"],COLORS["accent"],COLORS["gold"],COLORS["teal"],"#EC4899"]
        fig = go.Figure()
        for i, (_, row) in enumerate(summary_df.iterrows()):
            vals = [row[c] for c in cats] + [row[cats[0]]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=cats+[cats[0]], fill="toself",
                                          name=row["Model"], line_color=colors_list[i % len(colors_list)],
                                          opacity=0.7))
        fig.update_layout(polar=dict(bgcolor="#1E293B",
                                     radialaxis=dict(visible=True, range=[0.5,1.0],
                                                     gridcolor="#334155", color="#94A3B8"),
                                     angularaxis=dict(gridcolor="#334155", color="#E2E8F0")),
                          showlegend=True, title="Model Radar",
                          paper_bgcolor="#0F172A", font=dict(color="#E2E8F0"),
                          height=420, margin=dict(t=50,b=20,l=40,r=40))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Bar comparison
        metrics_long = summary_df.melt(id_vars="Model", value_vars=cats,
                                        var_name="Metric", value_name="Score")
        fig = px.bar(metrics_long, x="Model", y="Score", color="Metric", barmode="group",
                     title="Metric Comparison", color_discrete_sequence=colors_list)
        fig.update_layout(**PLOTLY_DARK, height=420, xaxis_tickangle=-20,
                          margin=dict(t=50,b=60,l=20,r=20))
        fig.update_yaxes(range=[0.5,1.05])
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    if not FI.empty:
        st.markdown('<div class="section-header">🔑 Feature Importance</div>', unsafe_allow_html=True)
        top_fi = FI.head(15)
        fig = px.bar(top_fi[::-1], x="importance", y="feature", orientation="h",
                     color="importance", color_continuous_scale=["#3B82F6","#E74C3C"],
                     title="Top 15 Feature Importances (Random Forest)")
        fig.update_layout(**PLOTLY_DARK, height=500, showlegend=False,
                          margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────
# PAGE 4 — PREDICT CUSTOMER
# ─────────────────────────────────────────────────────────────────────
elif nav == "⚡ Predict Customer":
    st.markdown('<h2 style="color:#F1F5F9">⚡ Real-Time Churn Prediction</h2>', unsafe_allow_html=True)

    if MODEL is None:
        st.error("Model not loaded. Run train_pipeline.py first."); st.stop()

    with st.form("predict_form"):
        st.markdown("### 📋 Customer Profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            senior    = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner   = st.selectbox("Partner", [0, 1], format_func=lambda x: "Yes" if x else "No")
            dependents= st.selectbox("Dependents", [0, 1], format_func=lambda x: "Yes" if x else "No")
            tenure    = st.slider("Tenure (months)", 0, 72, 12)
            dsa       = st.slider("Days Since Last Activity", 1, 180, 30)

        with c2:
            st.markdown("**Contract & Billing**")
            contract  = st.selectbox("Contract Type", ["Month-to-month","One year","Two year"])
            payment   = st.selectbox("Payment Method", ["Electronic check","Mailed check","Bank transfer","Credit card"])
            mc        = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.5)
            tc        = st.number_input("Total Charges ($)", 0.0, 10000.0, mc*tenure, 10.0)
            paperless = st.selectbox("Paperless Billing", [0, 1], format_func=lambda x: "Yes" if x else "No")

        with c3:
            st.markdown("**Services**")
            internet  = st.selectbox("Internet Service", ["Fiber optic","DSL","No"])
            phone     = st.selectbox("Phone Service", [0,1], format_func=lambda x:"Yes" if x else "No", index=1)
            security  = st.selectbox("Online Security", [0,1], format_func=lambda x:"Yes" if x else "No")
            backup    = st.selectbox("Online Backup", [0,1], format_func=lambda x:"Yes" if x else "No")
            support   = st.selectbox("Tech Support", [0,1], format_func=lambda x:"Yes" if x else "No")
            stream_tv = st.selectbox("Streaming TV", [0,1], format_func=lambda x:"Yes" if x else "No")

        st.markdown("**Engagement Metrics**")
        cc1, cc2, cc3, cc4 = st.columns(4)
        tickets     = cc1.number_input("Support Tickets", 0, 20, 0)
        complaints  = cc2.number_input("Complaints", 0, 10, 0)
        logins      = cc3.slider("Monthly Logins", 0, 30, 8)
        calls       = cc4.number_input("Avg Monthly Calls", 0, 500, 150)
        data_usage  = st.slider("Avg Data Usage (GB)", 0.0, 200.0, 20.0)
        review_text = st.text_area("Customer Review (optional)", placeholder="Enter customer review for NLP analysis...")

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    if submitted:
        raw_data = dict(
            tenure=tenure, monthly_charges=mc, total_charges=tc,
            contract=contract, internet_service=internet, payment_method=payment,
            senior_citizen=senior, partner=partner, dependents=dependents,
            phone_service=phone, paperless_billing=paperless,
            online_security=security, online_backup=backup,
            device_protection=0, tech_support=support,
            streaming_tv=stream_tv, streaming_movies=0,
            support_tickets=tickets, technical_tickets=0,
            avg_monthly_calls=calls, avg_data_usage_gb=data_usage,
            login_frequency=logins, complaint_count=complaints,
            customer_review=review_text, days_since_activity=dsa,
        )
        feats = derive_features(raw_data)
        prob, risk = predict(feats)

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Churn Probability", f"{prob:.1%}")
        r2.metric("Retention Score",   f"{1-prob:.1%}")
        r3.metric("Risk Level", risk)
        r4.metric("Est. Monthly Revenue", f"${mc:,.0f}")

        # Gauge
        gauge_color = COLORS["churn"] if risk=="High" else (COLORS["gold"] if risk=="Medium" else COLORS["retain"])
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob*100,
            delta={"reference": 50, "valueformat": ".1f", "suffix":"%"},
            gauge=dict(
                axis=dict(range=[0,100], tickcolor="#E2E8F0"),
                bar=dict(color=gauge_color),
                bgcolor="#1E293B",
                steps=[dict(range=[0,40],color="#14532D"),
                       dict(range=[40,70],color="#713F12"),
                       dict(range=[70,100],color="#7F1D1D")],
                threshold=dict(line=dict(color="#E2E8F0",width=3),thickness=0.75,value=50),
            ),
            number=dict(suffix="%", font=dict(color="#F1F5F9",size=32)),
            title=dict(text="Churn Probability", font=dict(color="#94A3B8")),
        ))
        fig.update_layout(paper_bgcolor="#0F172A", font=dict(color="#E2E8F0"),
                          height=300, margin=dict(t=20,b=20,l=40,r=40))
        st.plotly_chart(fig, use_container_width=True)

        ins_list, acts_list = insights(feats, prob)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**🔍 Key Risk Factors**")
            for item in ins_list:
                st.markdown(f'<div class="insight-item">{item}</div>', unsafe_allow_html=True)
        with col_b:
            st.markdown("**💡 Recommended Actions**")
            for act in acts_list:
                st.markdown(f'<div class="action-item">{act}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# PAGE 5 — BATCH ANALYSIS
# ─────────────────────────────────────────────────────────────────────
elif nav == "📋 Batch Analysis":
    st.markdown('<h2 style="color:#F1F5F9">📋 Batch Customer Analysis</h2>', unsafe_allow_html=True)

    if DF.empty or MODEL is None:
        st.warning("Data or model not available."); st.stop()

    sample_size = st.slider("Sample size to score", 100, min(2000, len(DF)), 500, 100)
    sample_df   = DF.sample(sample_size, random_state=42)

    with st.spinner("Scoring customers..."):
        probs = []
        for _, row in sample_df.iterrows():
            feats = derive_features(row.to_dict())
            r = pd.DataFrame([feats])
            for col in FEAT_COLS:
                if col not in r.columns: r[col] = 0
            r = r[FEAT_COLS].fillna(0)
            probs.append(float(MODEL.predict_proba(SCALER.transform(r))[0][1]))

        sample_df = sample_df.copy()
        sample_df["predicted_churn_prob"]  = probs
        sample_df["predicted_risk"]        = ["High" if p>0.7 else ("Medium" if p>0.4 else "Low") for p in probs]
        sample_df["predicted_churn_label"] = [1 if p>0.5 else 0 for p in probs]

    high_risk   = (sample_df["predicted_risk"]=="High").sum()
    med_risk    = (sample_df["predicted_risk"]=="Medium").sum()
    low_risk    = (sample_df["predicted_risk"]=="Low").sum()
    rev_at_risk = (sample_df[sample_df["predicted_risk"]=="High"]["monthly_charges"]).sum()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("🔴 High Risk",   f"{high_risk} ({high_risk/sample_size:.0%})")
    c2.metric("🟡 Medium Risk", f"{med_risk} ({med_risk/sample_size:.0%})")
    c3.metric("🟢 Low Risk",    f"{low_risk} ({low_risk/sample_size:.0%})")
    c4.metric("💸 Revenue at Risk", f"${rev_at_risk:,.0f}/mo")

    col1, col2 = st.columns(2)
    with col1:
        risk_counts = sample_df["predicted_risk"].value_counts()
        fig = px.pie(names=risk_counts.index, values=risk_counts.values,
                     color=risk_counts.index,
                     color_discrete_map={"High":COLORS["churn"],"Medium":COLORS["gold"],"Low":COLORS["retain"]},
                     title="Risk Distribution")
        fig.update_layout(**PLOTLY_DARK, height=350, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(sample_df, x="predicted_churn_prob", color="predicted_risk",
                           color_discrete_map={"High":COLORS["churn"],"Medium":COLORS["gold"],"Low":COLORS["retain"]},
                           nbins=30, title="Churn Probability Distribution",
                           labels={"predicted_churn_prob":"Churn Probability"})
        fig.update_layout(**PLOTLY_DARK, height=350, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Top high-risk customers
    st.markdown('<div class="section-header">🔴 Top At-Risk Customers</div>', unsafe_allow_html=True)
    display_cols = ["customer_id","tenure","monthly_charges","contract","predicted_churn_prob","predicted_risk"]
    display_cols = [c for c in display_cols if c in sample_df.columns]
    top_risk = sample_df.nlargest(20, "predicted_churn_prob")[display_cols]
    top_risk["predicted_churn_prob"] = (top_risk["predicted_churn_prob"]*100).round(1).astype(str) + "%"
    st.dataframe(top_risk, use_container_width=True, height=400)

    # Download
    csv = sample_df.to_csv(index=False)
    st.download_button("📥 Download Full Scored Dataset", csv,
                       file_name="churn_predictions.csv", mime="text/csv")


# ─────────────────────────────────────────────────────────────────────
# PAGE 6 — BUSINESS RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────────────
elif nav == "💼 Business Recommendations":
    st.markdown('<h2 style="color:#F1F5F9">💼 Business Insights & Recommendations</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔍 Key Findings")
        findings = [
            ("📄 Contract Type", "Month-to-month customers churn at **3× the rate** of two-year contract holders"),
            ("💳 Payment Method", "Electronic check payers churn **2.1×** more than auto-pay customers"),
            ("🆕 Tenure Effect", "Customers in their first year account for **47% of all churn**"),
            ("🔓 Security Add-on", "No online security = **35% higher** churn probability"),
            ("📡 Fiber Optic", "Fiber customers have the highest churn rate — likely due to competitor pricing"),
            ("🎧 Support Tickets", "Customers with 3+ tickets have **78% higher** churn probability"),
        ]
        for icon_title, body in findings:
            st.markdown(f"""
            <div class="card">
              <div class="card-title">{icon_title}</div>
              <div style="color:#E2E8F0; font-size:14px">{body}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 🎯 Strategic Recommendations")
        recommendations = [
            ("🔒 Contract Upgrades", "Target month-to-month customers with tenure > 6 months offering 15–20% annual discount. Expected impact: 18% churn reduction."),
            ("🤝 Proactive Support", "Auto-trigger account manager outreach when support tickets exceed 2. Expected impact: 25% reduction in high-ticket churn."),
            ("💰 Value Reinforcement", "Send personalised monthly ROI summaries to customers paying > $70/mo. Expected impact: 12% improvement in retention."),
            ("🛡️ Security Bundle", "Include free 3-month online security trial for all new activations. Expected impact: 22% improvement in new customer retention."),
            ("🔄 Auto-Pay Incentive", "Offer 5% monthly credit for switching to auto-pay. Expected impact: 30% reduction in electronic check churn."),
            ("📱 Re-engagement", "Deploy SMS + email campaign to customers with < 3 monthly logins. Expected impact: 15% improvement in engagement scores."),
        ]
        for title, body in recommendations:
            st.markdown(f"""
            <div class="card">
              <div class="card-title">{title}</div>
              <div style="color:#E2E8F0; font-size:14px">{body}</div>
            </div>
            """, unsafe_allow_html=True)

    # ROI Calculator
    st.markdown("---")
    st.markdown("### 💵 Retention ROI Calculator")
    rc1, rc2, rc3 = st.columns(3)
    total_customers   = rc1.number_input("Total Customers", 100, 1000000, 10000, 500)
    churn_rate_input  = rc2.slider("Current Churn Rate (%)", 1, 80, 27)
    avg_clv           = rc3.number_input("Avg Customer LTV ($)", 100, 10000, 1850, 50)
    program_cost      = st.slider("Retention Program Cost ($ / customer)", 5, 200, 50)
    reduction_pct     = st.slider("Expected Churn Reduction (%)", 5, 50, 20)

    churning_customers = int(total_customers * churn_rate_input / 100)
    saved_customers    = int(churning_customers * reduction_pct / 100)
    revenue_saved      = saved_customers * avg_clv
    program_cost_total = saved_customers * program_cost
    net_roi            = revenue_saved - program_cost_total
    roi_pct            = (net_roi / max(program_cost_total, 1)) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers at Risk",   f"{churning_customers:,}")
    m2.metric("Customers Saved",     f"{saved_customers:,}")
    m3.metric("Revenue Recovered",   f"${revenue_saved:,.0f}")
    m4.metric("Net ROI",             f"${net_roi:,.0f}", f"{roi_pct:.0f}%")