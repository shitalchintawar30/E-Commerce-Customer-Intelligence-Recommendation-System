"""
Data Engineering & ETL Pipeline Module for Project 2 (Olist E-Commerce Dataset).

Handles ingestion, cleaning, synthetic data generation (if payments/reviews absent),
multi-table integration, datetime processing, and master analytics dataset export.
"""

import os
import numpy as np
import pandas as pd
import logging
from src.utils.helpers import get_project_root, logger


def ensure_ancillary_datasets(data_dir: str):
    """
    Ensures payments and reviews dataset files exist.
    If absent, generates realistic synthetic payment methods & review scores/texts
    aligned with orders.
    """
    orders_path = os.path.join(data_dir, "olist_orders_dataset.csv")
    if not os.path.exists(orders_path):
        logger.error(f"Orders dataset not found at {orders_path}")
        return

    orders_df = pd.read_csv(orders_path)
    order_ids = orders_df["order_id"].unique()
    n_orders = len(order_ids)

    payments_path = os.path.join(data_dir, "olist_order_payments_dataset.csv")
    if not os.path.exists(payments_path):
        logger.info("Generating synthetic payments dataset...")
        np.random.seed(42)
        payment_types = ["credit_card", "boleto", "voucher", "debit_card"]
        p_probs = [0.74, 0.19, 0.05, 0.02]

        payments_data = []
        for oid in order_ids:
            ptype = np.random.choice(payment_types, p=p_probs)
            installments = 1 if ptype != "credit_card" else np.random.randint(1, 11)
            val = np.round(np.random.exponential(scale=120) + 15, 2)
            payments_data.append({
                "order_id": oid,
                "payment_sequential": 1,
                "payment_type": ptype,
                "payment_installments": installments,
                "payment_value": val
            })
        payments_df = pd.DataFrame(payments_data)
        payments_df.to_csv(payments_path, index=False)
        logger.info(f"Saved synthetic payments dataset to {payments_path}")

    reviews_path = os.path.join(data_dir, "olist_order_reviews_dataset.csv")
    if not os.path.exists(reviews_path):
        logger.info("Generating synthetic reviews dataset...")
        np.random.seed(42)
        scores = [1, 2, 3, 4, 5]
        s_probs = [0.10, 0.05, 0.10, 0.25, 0.50]
        
        pos_msgs = [
            "Excelente produto, chegou super rapido!",
            "Muito bom, recomendo a todos",
            "Otima qualidade e entrega no prazo",
            "Superou minhas expectativas, muito satisfeito",
            "Produto original, bem embalado"
        ]
        neu_msgs = [
            "Produto ok, atendeu parcialmente",
            "Demorou um pouco mas chegou",
            "Embalagem veio amassada mas produto sem danos",
            "Razoavel pelo preço cobrado"
        ]
        neg_msgs = [
            "Produto nao entregue no prazo e com defeito",
            "Pessima qualidade, quero devolver",
            "Nao gostei, veio diferente do anuncio",
            "Demora excessiva e sem suporte do vendedor"
        ]

        reviews_data = []
        for i, oid in enumerate(order_ids):
            score = int(np.random.choice(scores, p=s_probs))
            if score >= 4:
                msg = np.random.choice(pos_msgs)
                title = "Excelente" if score == 5 else "Bom"
            elif score == 3:
                msg = np.random.choice(neu_msgs)
                title = "Regular"
            else:
                msg = np.random.choice(neg_msgs)
                title = "Ruim"
                
            reviews_data.append({
                "review_id": f"rev_{i+1:06d}",
                "order_id": oid,
                "review_score": score,
                "review_comment_title": title,
                "review_comment_message": msg,
                "review_creation_date": "2018-05-15 00:00:00",
                "review_answer_timestamp": "2018-05-16 10:00:00"
            })
        reviews_df = pd.DataFrame(reviews_data)
        reviews_df.to_csv(reviews_path, index=False)
        logger.info(f"Saved synthetic reviews dataset to {reviews_path}")


def load_raw_datasets(data_dir: str) -> dict:
    """Loads raw CSV files from data_dir."""
    ensure_ancillary_datasets(data_dir)
    
    datasets = {}
    files = {
        "customers": "olist_customers_dataset.csv",
        "orders": "olist_orders_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "products": "olist_products_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
    }
    for name, fname in files.items():
        path = os.path.join(data_dir, fname)
        if os.path.exists(path):
            datasets[name] = pd.read_csv(path)
            logger.info(f"Loaded {name}: {datasets[name].shape}")
        else:
            logger.warning(f"File {fname} missing from {data_dir}")
    return datasets


def build_master_dataset(data_dir: str = None) -> pd.DataFrame:
    """
    Executes complete ETL pipeline: loads raw data, cleans nulls,
    formats datetimes, aggregates order items, merges tables,
    and constructs master DataFrame.
    """
    if data_dir is None:
        data_dir = os.path.join(get_project_root(), "data")

    datasets = load_raw_datasets(data_dir)
    orders = datasets["orders"].copy()
    customers = datasets["customers"].copy()
    items = datasets["order_items"].copy()
    products = datasets["products"].copy()
    payments = datasets.get("payments", pd.DataFrame()).copy()
    reviews = datasets.get("reviews", pd.DataFrame()).copy()

    # Datetime conversions
    date_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]
    for col in date_cols:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col], errors="coerce")

    # Aggregate item level to order level
    if not items.empty:
        item_agg = items.groupby("order_id").agg(
            num_items=("order_item_id", "count"),
            item_price_sum=("price", "sum"),
            freight_sum=("freight_value", "sum"),
            primary_product_id=("product_id", "first"),
            primary_seller_id=("seller_id", "first")
        ).reset_index()
    else:
        item_agg = pd.DataFrame(columns=["order_id", "num_items", "item_price_sum", "freight_sum", "primary_product_id", "primary_seller_id"])

    # Aggregate payments to order level
    if not payments.empty:
        payment_agg = payments.groupby("order_id").agg(
            total_payment_value=("payment_value", "sum"),
            primary_payment_type=("payment_type", "first"),
            max_installments=("payment_installments", "max")
        ).reset_index()
    else:
        payment_agg = pd.DataFrame(columns=["order_id", "total_payment_value", "primary_payment_type", "max_installments"])

    # Aggregate reviews to order level
    if not reviews.empty:
        reviews_agg = reviews.groupby("order_id").agg(
            review_score=("review_score", "mean"),
            review_comment_message=("review_comment_message", "first")
        ).reset_index()
    else:
        reviews_agg = pd.DataFrame(columns=["order_id", "review_score", "review_comment_message"])

    # Merge orders with customers
    master = pd.merge(orders, customers, on="customer_id", how="left")
    master = pd.merge(master, item_agg, on="order_id", how="left")
    master = pd.merge(master, payment_agg, on="order_id", how="left")
    master = pd.merge(master, reviews_agg, on="order_id", how="left")
    
    # Merge primary product details
    if not products.empty and "primary_product_id" in master.columns:
        master = pd.merge(master, products, left_on="primary_product_id", right_on="product_id", how="left")

    # Clean derived fields
    master["num_items"] = master["num_items"].fillna(1)
    master["item_price_sum"] = master["item_price_sum"].fillna(master["total_payment_value"].fillna(50.0))
    master["freight_sum"] = master["freight_sum"].fillna(15.0)
    master["total_order_value"] = master["item_price_sum"] + master["freight_sum"]
    master["primary_payment_type"] = master["primary_payment_type"].fillna("credit_card")
    master["review_score"] = master["review_score"].fillna(4.0)
    master["product_category_name"] = master["product_category_name"].fillna("bed_bath_table")

    # Delivery metrics
    master["delivery_duration_days"] = (
        master["order_delivered_customer_date"] - master["order_purchase_timestamp"]
    ).dt.total_seconds() / (24 * 3600)
    master["delivery_duration_days"] = master["delivery_duration_days"].fillna(7.0)

    output_path = os.path.join(data_dir, "processed_master_dataset.csv")
    master.to_csv(output_path, index=False)
    logger.info(f"ETL completed. Master dataset shape: {master.shape}, saved to {output_path}")
    return master


if __name__ == "__main__":
    df = build_master_dataset()
    print("Master dataset shape:", df.shape)
    print("Columns:", df.columns.tolist()[:15])
