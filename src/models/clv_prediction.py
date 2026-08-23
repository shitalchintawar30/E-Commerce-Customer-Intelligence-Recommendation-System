"""
Module 6: Customer Lifetime Value (CLV) Prediction Model (Regression)

Trains regression models (Gradient Boosting, Random Forest) to predict projected
Customer Lifetime Value (12-month spend) based on historical purchasing behavior.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from src.utils.helpers import save_model, load_model, logger
from src.feature_engineering.rfm_analytics import compute_rfm_metrics


class CLVPredictionModel:
    def __init__(self):
        self.feature_cols = ["recency", "frequency", "monetary", "avg_order_value", "customer_tenure_days", "r_score", "f_score", "m_score"]

    def train(self, rfm_df: pd.DataFrame = None) -> dict:
        if rfm_df is None:
            rfm_df = compute_rfm_metrics()

        df = rfm_df.copy()
        
        # Target formula: Projected 12-Month CLV based on historical monetary and purchase frequency multiplier
        df["target_clv"] = df["monetary"] * (1.0 + (df["frequency"] - 1) * 0.35 + (df["customer_tenure_days"] / 365.0) * 0.15)
        df["target_clv"] = np.round(df["target_clv"], 2)

        X = df[self.feature_cols].fillna(0)
        y = df["target_clv"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        models = {
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
        }

        best_model = None
        best_name = None
        best_r2 = -float("inf")
        best_metrics = {}

        for name, reg in models.items():
            reg.fit(X_train, y_train)
            preds = reg.predict(X_test)

            mae = mean_absolute_error(y_test, preds)
            rmse = root_mean_squared_error(y_test, preds)
            r2 = r2_score(y_test, preds)

            logger.info(f"CLV model {name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")

            if r2 > best_r2:
                best_r2 = r2
                best_name = name
                best_model = reg
                best_metrics = {
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "r2_score": float(r2)
                }

        feature_importance = {}
        if hasattr(best_model, "feature_importances_"):
            for col, imp in zip(self.feature_cols, best_model.feature_importances_):
                feature_importance[col] = float(imp)

        artifact = {
            "model_name": best_name,
            "model": best_model,
            "feature_cols": self.feature_cols,
            "metrics": best_metrics,
            "feature_importance": feature_importance
        }

        save_model(artifact, "clv_prediction.pkl")
        logger.info(f"CLV Prediction model ({best_name}) saved with R2: {best_r2:.4f}")
        return artifact

    def predict(self, recency: float, frequency: float, monetary: float, tenure_days: float = 180.0) -> dict:
        artifact = load_model("clv_prediction.pkl")
        if artifact is None:
            artifact = self.train()

        reg = artifact["model"]
        feature_cols = artifact["feature_cols"]

        aov = monetary / max(frequency, 1)
        r_s = 5 if recency < 30 else (4 if recency < 60 else (3 if recency < 90 else (2 if recency < 180 else 1)))
        f_s = 1 if frequency == 1 else (2 if frequency == 2 else 4)
        m_s = 5 if monetary > 500 else (3 if monetary > 150 else 1)

        input_df = pd.DataFrame([{
            "recency": recency,
            "frequency": frequency,
            "monetary": monetary,
            "avg_order_value": aov,
            "customer_tenure_days": tenure_days,
            "r_score": r_s,
            "f_score": f_s,
            "m_score": m_s
        }])[feature_cols]

        predicted_clv = float(np.round(max(monetary, reg.predict(input_df)[0]), 2))

        # Categorize CLV Tier
        if predicted_clv >= 1000:
            tier = "VIP / Platinum"
        elif predicted_clv >= 400:
            tier = "Gold"
        elif predicted_clv >= 150:
            tier = "Silver"
        else:
            tier = "Bronze"

        return {
            "predicted_clv": predicted_clv,
            "clv_tier": tier,
            "inputs": {"recency": recency, "frequency": frequency, "monetary": monetary},
            "model_used": artifact["model_name"]
        }


if __name__ == "__main__":
    model = CLVPredictionModel()
    res = model.train()
    print("Sample CLV prediction:", model.predict(20, 3, 350.0))
