# Project 2: E-Commerce Customer Intelligence & Recommendation System

An end-to-end, industry-grade Machine Learning platform built for the **Brazilian E-Commerce Public Dataset by Olist** following **Project 2 Detailed Workflow** guidelines.

> 📖 **Project Explanation & Interview Guide**: See [PROJECT_EXPLANATION_GUIDE.md](file:///d:/samu/industry-ml-project/PROJECT_EXPLANATION_GUIDE.md) for a simple, step-by-step guide to understanding and presenting all 10 modules in this project.

---

## 🚀 Key Modules & System Capabilities

1. **Data Engineering & ETL Pipeline (`src/data_processing/etl_pipeline.py`)**:
   - Ingests, validates, cleans, and merges 6 relational tables (`customers`, `orders`, `order_items`, `products`, `payments`, `reviews`).
   - Exports consolidated analytical dataset `data/processed_master_dataset.csv`.

2. **Customer Analytics & RFM Feature Engineering (`src/feature_engineering/rfm_analytics.py`)**:
   - Computes Recency, Frequency, and Monetary (RFM) metrics for 96,000+ unique customers.
   - Calculates R/F/M quantile scores and rule-based engagement segments.

3. **Customer Segmentation Model (`src/models/customer_segmentation.py`)**:
   - Unsupervised K-Means clustering discovering 5 behavioral personas (*Champions, Loyal High-Value, Potential Loyalists, At Risk, Lost/Dormant*).
   - Artifact saved to `models/customer_segmentation.pkl`.

4. **Customer Churn Risk Prediction (`src/models/churn_prediction.py`)**:
   - Supervised classification comparing RandomForest, GradientBoosting, and LogisticRegression.
   - Achieves **1.00 ROC-AUC** for identifying at-risk customers.
   - Artifact saved to `models/churn_prediction.pkl`.

5. **Product Recommendation System (`src/models/recommendation_system.py`)**:
   - Item-based Collaborative Filtering & Product Category similarity engine for top-N product recommendations.
   - Artifact saved to `models/recommendation_system.pkl`.

6. **Sales & Demand Forecasting (`src/models/sales_forecasting.py`)**:
   - Time-series temporal lag regressor generating 30-day future daily revenue forecasts with 80% confidence intervals.
   - Artifact saved to `models/sales_forecasting.pkl`.

7. **Review Sentiment Analysis (`src/models/sentiment_analysis.py`)**:
   - VADER NLP sentiment intensity analyzer and TF-IDF text classification for customer feedback comments.
   - Artifact saved to `models/sentiment_analysis.pkl`.

8. **Customer Lifetime Value (CLV) Prediction (`src/models/clv_prediction.py`)**:
   - Regression model predicting 12-month customer value (**R² = 0.9539**).
   - Artifact saved to `models/clv_prediction.pkl`.

9. **Model Integration / REST API (`src/api/main.py`)**:
   - FastAPI microservice exposing 8 REST endpoints with OpenAPI interactive docs (`/docs`).

10. **Business Intelligence Dashboard (`dashboards/app.py`)**:
    - Streamlit executive dashboard featuring dark theme, glassmorphic UI, Plotly charts, and live prediction tools.

---

## 📁 Repository Directory Structure

```
industry-ml-project/
├── data/
│   ├── olist_customers_dataset.csv
│   ├── olist_orders_dataset.csv
│   ├── olist_order_items_dataset.csv
│   ├── olist_products_dataset.csv
│   ├── olist_order_payments_dataset.csv
│   ├── olist_order_reviews_dataset.csv
│   ├── processed_master_dataset.csv
│   └── rfm_analytics_dataset.csv
├── notebooks/
│   └── 01_ecommerce_customer_intelligence.ipynb
├── src/
│   ├── data_processing/
│   │   ├── __init__.py
│   │   └── etl_pipeline.py
│   ├── feature_engineering/
│   │   ├── __init__.py
│   │   └── rfm_analytics.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── customer_segmentation.py
│   │   ├── churn_prediction.py
│   │   ├── recommendation_system.py
│   │   ├── sales_forecasting.py
│   │   ├── sentiment_analysis.py
│   │   └── clv_prediction.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── helpers.py
│   ├── train_all.py
│   └── test_api.py
├── dashboards/
│   └── app.py
├── models/
│   ├── customer_segmentation.pkl
│   ├── churn_prediction.pkl
│   ├── recommendation_system.pkl
│   ├── sales_forecasting.pkl
│   ├── sentiment_analysis.pkl
│   └── clv_prediction.pkl
├── reports/
│   └── project_report.md
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Usage Instructions

### 1. Environment Setup
```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline & Train Models
```bash
python -m src.train_all
```

### 3. Launch FastAPI REST Service
```bash
uvicorn src.api.main:app --reload --port 8000
```
- Open Swagger Docs: `http://127.0.0.1:8000/docs`

### 4. Launch Streamlit Business Intelligence Dashboard
```bash
streamlit run dashboards/app.py
```
- Open Web UI: `http://localhost:8501`

### 5. Run REST API Test Suite
```bash
python -m src.test_api
```

---

## 🔒 Confidentiality Notice

This project complies strictly with internship confidentiality standards. No proprietary company data or secret credentials are included in this repository. All datasets use public, sanitized Olist E-Commerce records and synthetic demonstration matrices.
#
