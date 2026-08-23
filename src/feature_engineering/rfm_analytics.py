"""
RFM Analytics & Customer Behavior Feature Engineering Module for Project 2.

Calculates Recency, Frequency, Monetary value per customer_unique_id,
generates RFM scores, quantiles, and rule-based engagement labels.
"""

import os
import numpy as np
import pandas as pd
from src.utils.helpers import get_project_root, logger
from src.data_processing.etl_pipeline import build_master_dataset


def compute_rfm_metrics(master_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Computes RFM metrics per unique customer.
    
    Recency: Days between latest purchase date and benchmark snapshot date.
    Frequency: Total count of unique orders.
    Monetary: Total sum of total_order_value.
    """
    if master_df is None:
        master_df = build_master_dataset()

    df = master_df.copy()
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])

    snapshot_date = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("customer_unique_id").agg(
        recency=("order_purchase_timestamp", lambda x: (snapshot_date - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("total_order_value", "sum"),
        avg_order_value=("total_order_value", "mean"),
        first_purchase_date=("order_purchase_timestamp", "min"),
        last_purchase_date=("order_purchase_timestamp", "max"),
        primary_city=("customer_city", "first"),
        primary_state=("customer_state", "first"),
        fav_category=("product_category_name", "first")
    ).reset_index()

    rfm["customer_tenure_days"] = (snapshot_date - rfm["first_purchase_date"]).dt.days

    # Calculate R, F, M Scores (1 to 5)
    # Recency: lower days -> higher score 5
    rfm["r_score"] = pd.qcut(rfm["recency"].rank(method="first", ascending=False), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    # Frequency: since most orders = 1 in Olist, use rank/binned approach
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    
    # Monetary: higher spend -> higher score 5
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)

    rfm["rfm_composite"] = rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)
    rfm["rfm_score_mean"] = (rfm["r_score"] + rfm["f_score"] + rfm["m_score"]) / 3.0

    # Rule-based Customer Segment
    def assign_rfm_segment(row):
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif f >= 3 and m >= 3:
            return "Loyal Customers"
        elif r >= 4 and f <= 2:
            return "Promising & New"
        elif r <= 2 and f >= 3:
            return "At Risk"
        elif r <= 2 and f <= 2 and m <= 2:
            return "Lost Customers"
        else:
            return "Needs Attention"

    rfm["rfm_segment"] = rfm.apply(assign_rfm_segment, axis=1)

    output_path = os.path.join(get_project_root(), "data", "rfm_analytics_dataset.csv")
    rfm.to_csv(output_path, index=False)
    logger.info(f"RFM analytics completed for {len(rfm)} customers, saved to {output_path}")
    return rfm


if __name__ == "__main__":
    rfm_df = compute_rfm_metrics()
    print("RFM Shape:", rfm_df.shape)
    print(rfm_df[["customer_unique_id", "recency", "frequency", "monetary", "rfm_segment"]].head())
