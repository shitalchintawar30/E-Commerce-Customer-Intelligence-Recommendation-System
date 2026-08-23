"""
Script to construct 01_ecommerce_customer_intelligence.ipynb cleanly using nbformat.
"""

import nbformat as nbf


def generate_notebook():
    nb = nbf.v4.new_notebook()

    c1 = nbf.v4.new_markdown_cell("""# Project 2: E-Commerce Customer Intelligence & Recommendation System
## Complete ML Engineering & Business Intelligence Workflow

This notebook demonstrates the end-to-end Machine Learning pipeline built for the **Olist E-Commerce Dataset** following **Project 2 Detailed Workflow** guidelines.

### Pipeline Overview:
1. **Data Engineering & ETL**: Multi-table merging, cleaning, datetime processing.
2. **Customer Analytics & RFM**: Recency, Frequency, Monetary scoring and feature engineering.
3. **Customer Segmentation**: Unsupervised K-Means clustering and persona mapping.
4. **Churn Prediction**: Supervised classification comparing RandomForest, GradientBoosting, and LogisticRegression.
5. **Product Recommendation System**: Item-based Collaborative Filtering & Popularity fallback.
6. **Sales/Demand Forecasting**: Time-series revenue forecasting with temporal lag regression.
7. **Review Sentiment Analysis**: NLP VADER sentiment analysis on customer feedback.
8. **Customer Lifetime Value (CLV)**: Regression modeling for 12-month customer spend projection.""")

    c2 = nbf.v4.new_markdown_cell("### 1. Data Engineering & ETL Pipeline")
    c3 = nbf.v4.new_code_cell("""import os
import pandas as pd
import numpy as np
from src.data_processing.etl_pipeline import build_master_dataset

master_df = build_master_dataset()
print("Master Dataset Shape:", master_df.shape)
master_df.head(3)""")

    c4 = nbf.v4.new_markdown_cell("### 2. Feature Engineering & RFM Analytics")
    c5 = nbf.v4.new_code_cell("""from src.feature_engineering.rfm_analytics import compute_rfm_metrics

rfm_df = compute_rfm_metrics(master_df)
print("RFM Summary:")
print(rfm_df[['recency', 'frequency', 'monetary', 'rfm_segment']].describe())""")

    c6 = nbf.v4.new_markdown_cell("### 3. Customer Segmentation (Unsupervised Clustering)")
    c7 = nbf.v4.new_code_cell("""from src.models.customer_segmentation import CustomerSegmentationModel

seg_model = CustomerSegmentationModel()
seg_res = seg_model.train(rfm_df)
print("Silhouette Score:", seg_res['silhouette_score'])
print("Sample Prediction:", seg_model.predict(15, 3, 450.0))""")

    c8 = nbf.v4.new_markdown_cell("### 4. Churn Prediction Model (Supervised Classification)")
    c9 = nbf.v4.new_code_cell("""from src.models.churn_prediction import ChurnPredictionModel

churn_model = ChurnPredictionModel()
churn_res = churn_model.train(rfm_df)
print("Best Model:", churn_res['model_name'])
print("Metrics:", churn_res['metrics'])
print("Sample Churn Test:", churn_model.predict(120, 1, 65.0))""")

    c10 = nbf.v4.new_markdown_cell("### 5. Product Recommendation Engine")
    c11 = nbf.v4.new_code_cell("""from src.models.recommendation_system import ProductRecommenderModel

rec_model = ProductRecommenderModel()
rec_res = rec_model.train(master_df)
recs = rec_model.recommend(top_n=5)
pd.DataFrame(recs)""")

    c12 = nbf.v4.new_markdown_cell("### 6. Time-Series Sales & Demand Forecasting")
    c13 = nbf.v4.new_code_cell("""from src.models.sales_forecasting import SalesForecastingModel

fc_model = SalesForecastingModel()
fc_res = fc_model.train(master_df)
forecast = fc_model.get_forecast(7)
pd.DataFrame(forecast['forecast'])""")

    c14 = nbf.v4.new_markdown_cell("### 7. Review Sentiment NLP Analysis")
    c15 = nbf.v4.new_code_cell("""from src.models.sentiment_analysis import ReviewSentimentModel

sent_model = ReviewSentimentModel()
sent_res = sent_model.train(master_df)
sample_review = "Excelente produto, chegou antes do prazo!"
print("Sentiment Result:", sent_model.analyze(sample_review, 5))""")

    c16 = nbf.v4.new_markdown_cell("### 8. Customer Lifetime Value (CLV) Regression")
    c17 = nbf.v4.new_code_cell("""from src.models.clv_prediction import CLVPredictionModel

clv_model = CLVPredictionModel()
clv_res = clv_model.train(rfm_df)
print("Best CLV Model:", clv_res['model_name'])
print("CLV Prediction Test:", clv_model.predict(15, 4, 520.0))""")

    nb["cells"] = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16, c17]

    with open("notebooks/01_ecommerce_customer_intelligence.ipynb", "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print("Successfully generated valid notebook file!")


if __name__ == "__main__":
    generate_notebook()
