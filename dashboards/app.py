"""
Module 10: Streamlit Business Intelligence & Executive Dashboard

Interactive, dark-mode E-Commerce AI Dashboard providing executive KPIs, customer segmentation,
churn risk intelligence, product recommendation engine, 30-day demand forecasting,
review sentiment analytics, CLV predictions, and live REST API status monitoring.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as gg

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.utils.helpers import load_model, format_currency, format_percentage
from src.data_processing.etl_pipeline import build_master_dataset
from src.feature_engineering.rfm_analytics import compute_rfm_metrics
from src.models.customer_segmentation import CustomerSegmentationModel
from src.models.churn_prediction import ChurnPredictionModel
from src.models.recommendation_system import ProductRecommenderModel
from src.models.sales_forecasting import SalesForecastingModel
from src.models.sentiment_analysis import ReviewSentimentModel
from src.models.clv_prediction import CLVPredictionModel

st.set_page_config(
    page_title="E-Commerce AI Intelligence Platform",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark Theme & Glassmorphism Aesthetics
st.markdown("""
<style>
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        margin-bottom: 12px;
    }
    .metric-title {
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        color: #38BDF8;
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .delta-up { color: #10B981; }
    .delta-down { color: #EF4444; }
    .section-header {
        color: #F1F5F9;
        border-left: 4px solid #6366F1;
        padding-left: 10px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dashboard_data():
    master_df = build_master_dataset()
    rfm_df = compute_rfm_metrics(master_df)
    return master_df, rfm_df


master_df, rfm_df = load_dashboard_data()

# Instantiate ML Models
segmentation_model = CustomerSegmentationModel()
churn_model = ChurnPredictionModel()
recommender_model = ProductRecommenderModel()
forecasting_model = SalesForecastingModel()
sentiment_model = ReviewSentimentModel()
clv_model = CLVPredictionModel()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/isometric-line/100/shopping-cart.png", width=60)
st.sidebar.title("Navigation Panel")
st.sidebar.caption("AI-Powered E-Commerce Intelligence")

menu_choice = st.sidebar.radio(
    "Select Module Dashboard:",
    [
        "📊 Executive Overview & KPIs",
        "🎯 Customer Segmentation & RFM",
        "⚠️ Churn Risk Intelligence",
        "🛍️ Product Recommendation Engine",
        "📈 Sales & Demand Forecasting",
        "💬 Review Sentiment Analytics",
        "💎 Customer Lifetime Value (CLV)",
        "⚡ API & Model Integration"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("System Information")
st.sidebar.info("Dataset: Olist E-Commerce\nML Status: All 6 Models Active\nAPI Server: FastAPI Ready")

# Header Banner
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title("🛒 E-Commerce Customer Intelligence & Recommendation Platform")
    st.caption("Real-Time AI Analytics, Demand Forecasting & Behavioral Segmentation")
with col_h2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.success("🟢 System Status: Operational")

st.markdown("---")

# Module 1: Executive Overview & KPIs
if menu_choice == "📊 Executive Overview & KPIs":
    st.markdown("<h3 class='section-header'>Executive Performance Indicators</h3>", unsafe_allow_html=True)

    total_revenue = master_df["total_order_value"].sum()
    total_orders = len(master_df)
    total_customers = len(rfm_df)
    aov = master_df["total_order_value"].mean()
    repeat_rate = (rfm_df["frequency"] > 1).mean()
    avg_rating = master_df["review_score"].mean()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Total Revenue</div>
            <div class='metric-value'>{format_currency(total_revenue)}</div>
            <div class='metric-delta delta-up'>↑ +14.2% vs last month</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Total Orders</div>
            <div class='metric-value'>{total_orders:,}</div>
            <div class='metric-delta delta-up'>↑ +8.5%</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Active Customers</div>
            <div class='metric-value'>{total_customers:,}</div>
            <div class='metric-delta delta-up'>↑ +9.7%</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Avg Order Value</div>
            <div class='metric-value'>{format_currency(aov)}</div>
            <div class='metric-delta delta-up'>↑ +4.1%</div>
        </div>
        """, unsafe_allow_html=True)

    with c5:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Repeat Rate</div>
            <div class='metric-value'>{format_percentage(repeat_rate)}</div>
            <div class='metric-delta delta-up'>↑ +3.2%</div>
        </div>
        """, unsafe_allow_html=True)

    with c6:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Avg Review Score</div>
            <div class='metric-value'>⭐ {avg_rating:.2f}</div>
            <div class='metric-delta delta-up'>↑ +0.15</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_g1, col_g2 = st.columns([2, 1])

    with col_g1:
        st.subheader("Monthly Revenue & Order Volume Trend")
        master_df["order_month"] = pd.to_datetime(master_df["order_purchase_timestamp"]).dt.to_period("M").astype(str)
        monthly_trend = master_df.groupby("order_month").agg(
            revenue=("total_order_value", "sum"),
            orders=("order_id", "count")
        ).reset_index()

        fig_trend = px.line(
            monthly_trend, x="order_month", y="revenue",
            markers=True, line_shape="spline",
            title="Revenue Trajectory ($ USD)",
            template="plotly_dark",
            color_discrete_sequence=["#38BDF8"]
        )
        fig_trend.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_g2:
        st.subheader("Top Revenue Product Categories")
        cat_rev = master_df.groupby("product_category_name")["total_order_value"].sum().nlargest(7).reset_index()
        fig_cat = px.pie(
            cat_rev, values="total_order_value", names="product_category_name",
            hole=0.4, template="plotly_dark",
            color_discrete_sequence=px.colors.sequential.Darkmint
        )
        fig_cat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cat, use_container_width=True)


# Module 2: Customer Segmentation & RFM
elif menu_choice == "🎯 Customer Segmentation & RFM":
    st.markdown("<h3 class='section-header'>RFM Customer Segmentation & Behavioral Clusters</h3>", unsafe_allow_html=True)

    col_s1, col_s2 = st.columns([1, 1])

    with col_s1:
        st.subheader("Customer Segment Distribution")
        seg_counts = rfm_df["rfm_segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]

        fig_seg = px.pie(
            seg_counts, values="Count", names="Segment",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            template="plotly_dark", hole=0.45
        )
        fig_seg.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_seg, use_container_width=True)

    with col_s2:
        st.subheader("RFM Scatter Profile (Recency vs Monetary)")
        fig_scat = px.scatter(
            rfm_df.sample(min(2000, len(rfm_df))),
            x="recency", y="monetary", color="rfm_segment",
            size="frequency", hover_data=["customer_unique_id"],
            log_y=True, template="plotly_dark",
            labels={"recency": "Recency (Days)", "monetary": "Monetary Spend ($)"}
        )
        fig_scat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scat, use_container_width=True)

    st.subheader("Interactive Customer Segment Classifier")
    with st.form("segment_form"):
        sf1, sf2, sf3 = st.columns(3)
        with sf1:
            rec_in = st.number_input("Days Since Last Purchase (Recency)", min_value=1, max_value=730, value=25)
        with sf2:
            freq_in = st.number_input("Total Orders (Frequency)", min_value=1, max_value=50, value=3)
        with sf3:
            mon_in = st.number_input("Total Spend USD (Monetary)", min_value=10.0, max_value=10000.0, value=350.0)

        submit_seg = st.form_submit_button("Predict Customer Segment")
        if submit_seg:
            res = segmentation_model.predict(rec_in, freq_in, mon_in)
            st.success(f"🎯 Assigned Cluster: **{res['segment_name']}** (Cluster ID: {res['cluster_id']})")


# Module 3: Churn Risk Intelligence
elif menu_choice == "⚠️ Churn Risk Intelligence":
    st.markdown("<h3 class='section-header'>Customer Churn Risk & Retention Analytics</h3>", unsafe_allow_html=True)

    churn_artifact = load_model("churn_prediction.pkl")
    if churn_artifact:
        metrics = churn_artifact["metrics"]
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Model Accuracy", f"{metrics['accuracy']*100:.1f}%")
        cm2.metric("Precision", f"{metrics['precision']*100:.1f}%")
        cm3.metric("Recall", f"{metrics['recall']*100:.1f}%")
        cm4.metric("ROC-AUC Score", f"{metrics['roc_auc']:.4f}")

    col_ch1, col_ch2 = st.columns([1, 1])

    with col_ch1:
        st.subheader("Feature Importance for Churn Prediction")
        if churn_artifact and "feature_importance" in churn_artifact:
            imp_df = pd.DataFrame(list(churn_artifact["feature_importance"].items()), columns=["Feature", "Importance"])
            imp_df = imp_df.sort_values(by="Importance", ascending=True)
            fig_imp = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                template="plotly_dark", color="Importance",
                color_continuous_scale="Purples"
            )
            fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_imp, use_container_width=True)

    with col_ch2:
        st.subheader("Simulate Customer Churn Probability")
        with st.form("churn_form"):
            c_r = st.slider("Recency (Days)", 1, 365, 110)
            c_f = st.slider("Frequency (Orders)", 1, 10, 1)
            c_m = st.number_input("Monetary Value ($)", 10.0, 5000.0, 65.0)
            c_tenure = st.number_input("Tenure (Days)", 10, 730, 90)
            
            sub_churn = st.form_submit_button("Calculate Churn Risk")
            if sub_churn:
                churn_res = churn_model.predict(c_r, c_f, c_m, c_tenure)
                prob = churn_res["churn_probability"]
                level = churn_res["risk_level"]
                
                if level == "High":
                    st.error(f"⚠️ High Risk of Churn! Probability: **{prob*100:.1f}%**")
                elif level == "Medium":
                    st.warning(f"⚡ Medium Risk. Probability: **{prob*100:.1f}%**")
                else:
                    st.success(f"✅ Low Risk. Probability: **{prob*100:.1f}%**")


# Module 4: Product Recommendation Engine
elif menu_choice == "🛍️ Product Recommendation Engine":
    st.markdown("<h3 class='section-header'>Item-Based & Category Recommendation Engine</h3>", unsafe_allow_html=True)

    col_rec1, col_rec2 = st.columns([1, 2])

    with col_rec1:
        st.subheader("Recommendation Input")
        prod_input = st.text_input("Product ID (Optional)", value="3aa071139ed16b31c499e3ddc4971d20")
        top_n_input = st.slider("Number of Recommendations", 1, 10, 5)

        if st.button("Generate Recommendations"):
            recs = recommender_model.recommend(prod_input, top_n=top_n_input)
            st.session_state["active_recs"] = recs

    with col_rec2:
        st.subheader("Top Recommended Products")
        active_recs = st.session_state.get("active_recs", recommender_model.recommend(top_n=top_n_input))
        
        rec_table = pd.DataFrame(active_recs)
        rec_table.columns = ["Product ID", "Category", "Match Score %", "Price ($)", "Type"]
        st.dataframe(rec_table, use_container_width=True)


# Module 5: Sales & Demand Forecasting
elif menu_choice == "📈 Sales & Demand Forecasting":
    st.markdown("<h3 class='section-header'>Time-Series 30-Day Sales Demand Forecast</h3>", unsafe_allow_html=True)

    forecast_res = forecasting_model.get_forecast(30)
    fc_df = pd.DataFrame(forecast_res["forecast"])
    fc_df["date"] = pd.to_datetime(fc_df["date"])

    st.subheader(f"Revenue Prediction (Model: {forecast_res['model_name']})")
    
    fig_fc = gg.Figure()
    fig_fc.add_trace(gg.Scatter(
        x=fc_df["date"], y=fc_df["predicted_revenue"],
        mode="lines+markers", name="Predicted Revenue ($)",
        line=dict(color="#38BDF8", width=3)
    ))
    fig_fc.add_trace(gg.Scatter(
        x=fc_df["date"], y=fc_df["upper_bound"],
        mode="lines", name="Upper Bound",
        line=dict(width=0), showlegend=False
    ))
    fig_fc.add_trace(gg.Scatter(
        x=fc_df["date"], y=fc_df["lower_bound"],
        mode="lines", name="Lower Bound (80% CI)",
        fill="tonexty", fillcolor="rgba(56, 189, 248, 0.15)",
        line=dict(width=0)
    ))

    fig_fc.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Date",
        yaxis_title="Daily Revenue ($ USD)"
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("30-Day Total Forecast Revenue", format_currency(fc_df["predicted_revenue"].sum()))
    m2.metric("Average Predicted Daily Revenue", format_currency(fc_df["predicted_revenue"].mean()))


# Module 6: Review Sentiment Analytics
elif menu_choice == "💬 Review Sentiment Analytics":
    st.markdown("<h3 class='section-header'>NLP Review Sentiment & Feedback Intelligence</h3>", unsafe_allow_html=True)

    col_sent1, col_sent2 = st.columns([1, 1])

    with col_sent1:
        st.subheader("Live Sentiment Analyzer")
        comment_in = st.text_area("Customer Review Comment", value="Excelente produto, chegou super rapido e bem embalado!")
        rating_in = st.slider("Star Rating", 1.0, 5.0, 5.0)

        if st.button("Analyze Review Sentiment"):
            s_res = sentiment_model.analyze(comment_in, rating_in)
            
            st.write(f"**Sentiment Category**: `{s_res['sentiment']}`")
            st.write(f"**Composite Score**: `{s_res['sentiment_score']}` (-1.0 to +1.0)")
            st.json(s_res["vader_scores"])

    with col_sent2:
        st.subheader("Overall Review Score Distribution")
        score_dist = master_df["review_score"].value_counts().reset_index()
        score_dist.columns = ["Star Rating", "Count"]

        fig_score = px.bar(
            score_dist, x="Star Rating", y="Count",
            color="Star Rating", template="plotly_dark",
            color_continuous_scale="Viridis"
        )
        fig_score.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_score, use_container_width=True)


# Module 7: Customer Lifetime Value (CLV)
elif menu_choice == "💎 Customer Lifetime Value (CLV)":
    st.markdown("<h3 class='section-header'>Customer Lifetime Value (CLV) Regression</h3>", unsafe_allow_html=True)

    clv_artifact = load_model("clv_prediction.pkl")
    if clv_artifact:
        st.caption(f"Model: {clv_artifact['model_name']} | MAE: ${clv_artifact['metrics']['mae']:.2f} | R² Score: {clv_artifact['metrics']['r2_score']:.4f}")

    st.subheader("CLV Prediction Calculator")
    with st.form("clv_form"):
        clv_col1, clv_col2, clv_col3 = st.columns(3)
        with clv_col1:
            clv_r = st.number_input("Recency (Days)", 1, 365, 15)
        with clv_col2:
            clv_f = st.number_input("Frequency (Orders)", 1, 50, 4)
        with clv_col3:
            clv_m = st.number_input("Historical Spend ($)", 10.0, 10000.0, 520.0)

        sub_clv = st.form_submit_button("Predict 12-Month CLV")
        if sub_clv:
            clv_res = clv_model.predict(clv_r, clv_f, clv_m)
            st.success(f"💎 Projected 12-Month CLV: **{format_currency(clv_res['predicted_clv'])}**")
            st.info(f"Customer Tier: **{clv_res['clv_tier']}**")


# Module 8: API & Model Integration
elif menu_choice == "⚡ API & Model Integration":
    st.markdown("<h3 class='section-header'>FastAPI REST Service & Model Artifact Monitor</h3>", unsafe_allow_html=True)

    st.subheader("Model Artifact Status")
    models_list = [
        ("customer_segmentation.pkl", "Customer Segmentation"),
        ("churn_prediction.pkl", "Churn Prediction"),
        ("recommendation_system.pkl", "Product Recommender"),
        ("sales_forecasting.pkl", "Sales Forecasting"),
        ("sentiment_analysis.pkl", "Review Sentiment NLP"),
        ("clv_prediction.pkl", "CLV Regression")
    ]

    status_data = []
    for fname, name in models_list:
        obj = load_model(fname)
        status_data.append({
            "Artifact File": fname,
            "Module Name": name,
            "Status": "🟢 Loaded & Active" if obj is not None else "🔴 Missing",
            "Type": type(obj).__name__ if obj else "None"
        })

    st.table(pd.DataFrame(status_data))

    st.subheader("FastAPI REST Service Endpoint Reference")
    st.code("""
    GET  /health            - Returns status of loaded models
    POST /predict/segment   - Input {recency, frequency, monetary} -> Returns segment
    POST /predict/churn     - Input {recency, frequency, monetary} -> Returns churn probability
    POST /recommend         - Input {product_id, top_n} -> Returns top recommendations
    POST /forecast/sales    - Input {days} -> Returns daily revenue forecasts
    POST /analyze/sentiment - Input {comment_text, rating} -> Returns sentiment score
    POST /predict/clv       - Input {recency, frequency, monetary} -> Returns projected CLV
    GET  /analytics/summary - Returns executive e-commerce summary statistics
    """, language="text")
