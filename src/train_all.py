"""
Master Training Script for Project 2: E-Commerce Customer Intelligence & Recommendation System.

Runs ETL pipeline, feature engineering, and trains all 6 ML model modules sequentially.
"""

import time
from src.utils.helpers import logger
from src.data_processing.etl_pipeline import build_master_dataset
from src.feature_engineering.rfm_analytics import compute_rfm_metrics
from src.models.customer_segmentation import CustomerSegmentationModel
from src.models.churn_prediction import ChurnPredictionModel
from src.models.recommendation_system import ProductRecommenderModel
from src.models.sales_forecasting import SalesForecastingModel
from src.models.sentiment_analysis import ReviewSentimentModel
from src.models.clv_prediction import CLVPredictionModel


def run_pipeline():
    logger.info("=== Starting Project 2 Master Pipeline Execution ===")
    start_time = time.time()

    # Step 1: Data Engineering & ETL
    logger.info("Step 1/8: Executing ETL Pipeline...")
    master_df = build_master_dataset()
    logger.info(f"Master Dataset created: {master_df.shape}")

    # Step 2: Customer Analytics & RFM
    logger.info("Step 2/8: Computing RFM Analytics...")
    rfm_df = compute_rfm_metrics(master_df)
    logger.info(f"RFM Dataset created: {rfm_df.shape}")

    # Step 3: Customer Segmentation Model
    logger.info("Step 3/8: Training Customer Segmentation Model...")
    seg_model = CustomerSegmentationModel()
    seg_res = seg_model.train(rfm_df)
    logger.info(f"Segmentation Model complete. Silhouette: {seg_res['silhouette_score']:.4f}")

    # Step 4: Churn Prediction Model
    logger.info("Step 4/8: Training Churn Prediction Model...")
    churn_model = ChurnPredictionModel()
    churn_res = churn_model.train(rfm_df)
    logger.info(f"Churn Model complete. Best Model: {churn_res['model_name']} (AUC: {churn_res['metrics']['roc_auc']:.4f})")

    # Step 5: Product Recommendation System
    logger.info("Step 5/8: Training Recommendation System...")
    rec_model = ProductRecommenderModel()
    rec_res = rec_model.train(master_df)
    logger.info("Recommendation System complete.")

    # Step 6: Sales & Demand Forecasting
    logger.info("Step 6/8: Training Sales Forecasting Model...")
    fc_model = SalesForecastingModel()
    fc_res = fc_model.train(master_df)
    logger.info(f"Sales Forecasting complete. Best Model: {fc_res['model_name']} (RMSE: {fc_res['metrics']['rmse']:.2f})")

    # Step 7: Review Sentiment Analysis
    logger.info("Step 7/8: Training Sentiment Analysis Model...")
    sent_model = ReviewSentimentModel()
    sent_res = sent_model.train(master_df)
    logger.info(f"Sentiment Analysis complete. Accuracy: {sent_res['accuracy']:.4f}")

    # Step 8: Customer Lifetime Value Prediction
    logger.info("Step 8/8: Training Customer Lifetime Value Model...")
    clv_model = CLVPredictionModel()
    clv_res = clv_model.train(rfm_df)
    logger.info(f"CLV Model complete. Best Model: {clv_res['model_name']} (R2: {clv_res['metrics']['r2_score']:.4f})")

    elapsed = time.time() - start_time
    logger.info(f"=== Pipeline execution completed successfully in {elapsed:.2f} seconds ===")


if __name__ == "__main__":
    run_pipeline()
