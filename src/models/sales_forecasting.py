"""
Module 4: Sales & Demand Forecasting Model (Time-Series ML)

Aggregates daily sales revenue, constructs lag & rolling temporal features,
trains time-series ML regression models, and generates 30-day future demand forecasts.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from src.utils.helpers import save_model, load_model, logger
from src.data_processing.etl_pipeline import build_master_dataset


class SalesForecastingModel:
    def __init__(self, forecast_horizon: int = 30):
        self.forecast_horizon = forecast_horizon

    def _create_lag_features(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        df = daily_df.copy().sort_values(by="date")
        df["dayofweek"] = df["date"].dt.dayofweek
        df["day"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        
        for lag in [1, 7, 14, 21, 28]:
            df[f"lag_{lag}"] = df["revenue"].shift(lag)

        df["rolling_mean_7"] = df["revenue"].shift(1).rolling(7).mean()
        df["rolling_mean_14"] = df["revenue"].shift(1).rolling(14).mean()
        df["rolling_std_7"] = df["revenue"].shift(1).rolling(7).std()

        return df.dropna().reset_index(drop=True)

    def train(self, master_df: pd.DataFrame = None) -> dict:
        if master_df is None:
            master_df = build_master_dataset()

        df = master_df.copy()
        df["date"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.floor("d")

        daily = df.groupby("date").agg(
            revenue=("total_order_value", "sum"),
            order_count=("order_id", "count")
        ).reset_index()

        # Resample to ensure consecutive daily index
        full_date_range = pd.date_range(start=daily["date"].min(), end=daily["date"].max(), freq="D")
        daily = daily.set_index("date").reindex(full_date_range).fillna(0).reset_index()
        daily.rename(columns={"index": "date"}, inplace=True)

        features_df = self._create_lag_features(daily)
        feature_cols = [c for c in features_df.columns if c not in ["date", "revenue", "order_count"]]

        train_size = int(len(features_df) * 0.85)
        train_df = features_df.iloc[:train_size]
        test_df = features_df.iloc[train_size:]

        X_train, y_train = train_df[feature_cols], train_df["revenue"]
        X_test, y_test = test_df[feature_cols], test_df["revenue"]

        models = {
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "Ridge": Ridge()
        }

        best_model = None
        best_name = None
        best_rmse = float("inf")
        best_mae = 0.0

        for name, reg in models.items():
            reg.fit(X_train, y_train)
            preds = reg.predict(X_test)
            rmse = root_mean_squared_error(y_test, preds)
            mae = mean_absolute_error(y_test, preds)

            logger.info(f"Forecasting model {name} -> RMSE: {rmse:.2f}, MAE: {mae:.2f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_mae = mae
                best_name = name
                best_model = reg

        # Generate 30-day future forecast
        future_forecasts = []
        last_date = daily["date"].max()
        history_df = features_df.copy()

        for i in range(1, self.forecast_horizon + 1):
            next_date = last_date + pd.Timedelta(days=i)
            # Build feature vector dynamically
            last_revs = history_df["revenue"].tolist()
            feat_dict = {
                "dayofweek": next_date.dayofweek,
                "day": next_date.day,
                "month": next_date.month,
                "lag_1": last_revs[-1],
                "lag_7": last_revs[-7] if len(last_revs) >= 7 else last_revs[-1],
                "lag_14": last_revs[-14] if len(last_revs) >= 14 else last_revs[-1],
                "lag_21": last_revs[-21] if len(last_revs) >= 21 else last_revs[-1],
                "lag_28": last_revs[-28] if len(last_revs) >= 28 else last_revs[-1],
                "rolling_mean_7": np.mean(last_revs[-7:]),
                "rolling_mean_14": np.mean(last_revs[-14:]),
                "rolling_std_7": np.std(last_revs[-7:]) if len(last_revs) >= 7 else 0.0
            }
            input_row = pd.DataFrame([feat_dict])[feature_cols]
            pred_val = float(max(0, best_model.predict(input_row)[0]))
            
            future_forecasts.append({
                "date": next_date.strftime("%Y-%m-%d"),
                "predicted_revenue": round(pred_val, 2),
                "lower_bound": round(max(0, pred_val - best_rmse * 0.8), 2),
                "upper_bound": round(pred_val + best_rmse * 0.8, 2)
            })

            # Append synthetic row to history for step-ahead forecasting
            new_row = feat_dict.copy()
            new_row["date"] = next_date
            new_row["revenue"] = pred_val
            history_df = pd.concat([history_df, pd.DataFrame([new_row])], ignore_index=True)

        artifact = {
            "model_name": best_name,
            "model": best_model,
            "feature_cols": feature_cols,
            "metrics": {"mae": float(best_mae), "rmse": float(best_rmse)},
            "historical_daily": daily.tail(60).to_dict(orient="records"),
            "future_forecasts": future_forecasts
        }

        save_model(artifact, "sales_forecasting.pkl")
        logger.info(f"Sales Forecasting model ({best_name}) saved.")
        return artifact

    def get_forecast(self, days: int = 30) -> dict:
        artifact = load_model("sales_forecasting.pkl")
        if artifact is None:
            artifact = self.train()

        return {
            "model_name": artifact["model_name"],
            "metrics": artifact["metrics"],
            "forecast": artifact["future_forecasts"][:days]
        }


if __name__ == "__main__":
    model = SalesForecastingModel()
    res = model.train()
    print("Forecast sample:", res["future_forecasts"][:3])
