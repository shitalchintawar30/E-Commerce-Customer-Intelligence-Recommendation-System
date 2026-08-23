"""
Module 2: Customer Churn Prediction Model (Classification)

Trains supervised classification models (Random Forest, Gradient Boosting, Logistic Regression)
to predict customer churn probability based on purchase history and engagement metrics.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from src.utils.helpers import save_model, load_model, logger
from src.feature_engineering.rfm_analytics import compute_rfm_metrics


class ChurnPredictionModel:
    def __init__(self, churn_threshold_days: int = 90):
        self.churn_threshold_days = churn_threshold_days
        self.feature_cols = ["recency", "frequency", "monetary", "avg_order_value", "customer_tenure_days", "r_score", "f_score", "m_score"]

    def train(self, rfm_df: pd.DataFrame = None) -> dict:
        """Trains multiple classifiers and saves the top-performing model."""
        if rfm_df is None:
            rfm_df = compute_rfm_metrics()

        df = rfm_df.copy()
        df["is_churned"] = (df["recency"] > self.churn_threshold_days).astype(int)

        X = df[self.feature_cols].fillna(0)
        y = df["is_churned"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        models = {
            "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
        }

        best_model_name = None
        best_auc = -1
        best_model_obj = None
        best_metrics = {}

        for name, clf in models.items():
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else y_pred

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_proba)
            cm = confusion_matrix(y_test, y_pred).tolist()

            logger.info(f"Model {name} -> ACC: {acc:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")

            if auc > best_auc:
                best_auc = auc
                best_model_name = name
                best_model_obj = clf
                best_metrics = {
                    "accuracy": float(acc),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1_score": float(f1),
                    "roc_auc": float(auc),
                    "confusion_matrix": cm
                }

        # Feature importances if available
        feature_importance = {}
        if hasattr(best_model_obj, "feature_importances_"):
            for col, imp in zip(self.feature_cols, best_model_obj.feature_importances_):
                feature_importance[col] = float(imp)

        artifact = {
            "model_name": best_model_name,
            "model": best_model_obj,
            "feature_cols": self.feature_cols,
            "metrics": best_metrics,
            "feature_importance": feature_importance
        }

        save_model(artifact, "churn_prediction.pkl")
        logger.info(f"Best churn model ({best_model_name}) saved with ROC-AUC: {best_auc:.4f}")
        return artifact

    def predict(self, recency: float, frequency: float, monetary: float, tenure_days: float = 120.0) -> dict:
        """Predicts churn probability and status for input metrics."""
        artifact = load_model("churn_prediction.pkl")
        if artifact is None:
            artifact = self.train()

        clf = artifact["model"]
        feature_cols = artifact["feature_cols"]

        aov = monetary / max(frequency, 1)
        r_s = 5 if recency < 30 else (4 if recency < 60 else (3 if recency < 90 else (2 if recency < 180 else 1)))
        f_s = 1 if frequency == 1 else (2 if frequency == 2 else 4)
        m_s = 5 if monetary > 500 else (3 if monetary > 150 else 1)

        input_data = pd.DataFrame([{
            "recency": recency,
            "frequency": frequency,
            "monetary": monetary,
            "avg_order_value": aov,
            "customer_tenure_days": tenure_days,
            "r_score": r_s,
            "f_score": f_s,
            "m_score": m_s
        }])[feature_cols]

        proba = clf.predict_proba(input_data)[0, 1] if hasattr(clf, "predict_proba") else 0.5
        is_churn = bool(proba >= 0.5)

        risk_level = "High" if proba >= 0.7 else ("Medium" if proba >= 0.4 else "Low")

        return {
            "churn_probability": float(np.round(proba, 4)),
            "is_churned": is_churn,
            "risk_level": risk_level,
            "model_used": artifact["model_name"]
        }


if __name__ == "__main__":
    model = ChurnPredictionModel()
    res = model.train()
    print("Sample churn prediction:", model.predict(120, 1, 80.0))
