"""
Module 9: Model Integration & REST API (FastAPI Service)

Exposes high-performance RESTful API endpoints for customer segmentation, churn prediction,
product recommendation, sales forecasting, sentiment NLP analysis, CLV prediction,
and business analytics summary.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import os
import pandas as pd
from src.utils.helpers import load_model, logger, get_project_root
from src.models.customer_segmentation import CustomerSegmentationModel
from src.models.churn_prediction import ChurnPredictionModel
from src.models.recommendation_system import ProductRecommenderModel
from src.models.sales_forecasting import SalesForecastingModel
from src.models.sentiment_analysis import ReviewSentimentModel
from src.models.clv_prediction import CLVPredictionModel

app = FastAPI(
    title="E-Commerce Customer Intelligence & Recommendation API",
    description="Production-grade ML REST Service for Olist E-Commerce Platform",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate models
segmentation_model = CustomerSegmentationModel()
churn_model = ChurnPredictionModel()
recommender_model = ProductRecommenderModel()
forecasting_model = SalesForecastingModel()
sentiment_model = ReviewSentimentModel()
clv_model = CLVPredictionModel()


# Pydantic Schemas
class SegmentRequest(BaseModel):
    recency: float = Field(..., example=25.0, description="Days since last order")
    frequency: float = Field(..., example=3.0, description="Total order count")
    monetary: float = Field(..., example=350.0, description="Total spend USD")


class ChurnRequest(BaseModel):
    recency: float = Field(..., example=110.0, description="Days since last purchase")
    frequency: float = Field(..., example=1.0, description="Total order count")
    monetary: float = Field(..., example=65.0, description="Total spend USD")
    tenure_days: Optional[float] = Field(90.0, description="Customer account tenure in days")


class RecommendRequest(BaseModel):
    product_id: Optional[str] = Field(None, example="3aa071139ed16b31c499e3ddc4971d20")
    category: Optional[str] = Field(None, example="cama_mesa_banho")
    top_n: Optional[int] = Field(5, ge=1, le=20)


class ForecastRequest(BaseModel):
    days: Optional[int] = Field(30, ge=1, le=90, description="Forecast horizon days")


class SentimentRequest(BaseModel):
    comment_text: str = Field(..., example="Excelente produto, entrega no prazo e embalagem perfeita!")
    rating: Optional[float] = Field(5.0, ge=1.0, le=5.0)


class CLVRequest(BaseModel):
    recency: float = Field(..., example=15.0)
    frequency: float = Field(..., example=4.0)
    monetary: float = Field(..., example=520.0)
    tenure_days: Optional[float] = Field(180.0)


@app.get("/")
def read_root():
    return {
        "status": "Online",
        "service": "E-Commerce Customer Intelligence & Recommendation API",
        "version": "2.0.0",
        "docs_url": "/docs"
    }


@app.get("/health")
def check_health():
    models_status = {
        "customer_segmentation": load_model("customer_segmentation.pkl") is not None,
        "churn_prediction": load_model("churn_prediction.pkl") is not None,
        "recommendation_system": load_model("recommendation_system.pkl") is not None,
        "sales_forecasting": load_model("sales_forecasting.pkl") is not None,
        "sentiment_analysis": load_model("sentiment_analysis.pkl") is not None,
        "clv_prediction": load_model("clv_prediction.pkl") is not None
    }
    all_ready = all(models_status.values())
    return {
        "status": "healthy" if all_ready else "degraded",
        "models_loaded": models_status
    }


@app.post("/predict/segment")
def predict_segment(req: SegmentRequest):
    try:
        return segmentation_model.predict(req.recency, req.frequency, req.monetary)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/churn")
def predict_churn(req: ChurnRequest):
    try:
        return churn_model.predict(req.recency, req.frequency, req.monetary, req.tenure_days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend")
def get_recommendations(req: RecommendRequest):
    try:
        return {
            "top_n": req.top_n,
            "recommendations": recommender_model.recommend(req.product_id, req.category, req.top_n)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast/sales")
def get_sales_forecast(req: ForecastRequest):
    try:
        return forecasting_model.get_forecast(req.days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/sentiment")
def analyze_sentiment(req: SentimentRequest):
    try:
        return sentiment_model.analyze(req.comment_text, req.rating)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/clv")
def predict_clv(req: CLVRequest):
    try:
        return clv_model.predict(req.recency, req.frequency, req.monetary, req.tenure_days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analytics/summary")
def get_analytics_summary():
    try:
        root = get_project_root()
        rfm_path = os.path.join(root, "data", "rfm_analytics_dataset.csv")
        master_path = os.path.join(root, "data", "processed_master_dataset.csv")

        if os.path.exists(rfm_path):
            rfm = pd.read_csv(rfm_path)
            total_customers = len(rfm)
            avg_recency = float(round(rfm["recency"].mean(), 1))
            avg_monetary = float(round(rfm["monetary"].mean(), 2))
            segments = rfm["rfm_segment"].value_counts().to_dict()
        else:
            total_customers, avg_recency, avg_monetary, segments = 0, 0, 0, {}

        if os.path.exists(master_path):
            master = pd.read_csv(master_path)
            total_revenue = float(round(master["total_order_value"].sum(), 2))
            total_orders = len(master)
            avg_order_val = float(round(master["total_order_value"].mean(), 2))
            avg_review = float(round(master["review_score"].mean(), 2))
        else:
            total_revenue, total_orders, avg_order_val, avg_review = 0, 0, 0, 0

        return {
            "total_revenue": total_revenue,
            "total_orders": total_orders,
            "total_customers": total_customers,
            "average_order_value": avg_order_val,
            "average_customer_spend": avg_monetary,
            "average_recency_days": avg_recency,
            "average_review_score": avg_review,
            "segment_breakdown": segments
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
