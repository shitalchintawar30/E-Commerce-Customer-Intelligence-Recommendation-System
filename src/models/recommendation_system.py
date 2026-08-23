"""
Module 3: Product Recommendation System (Collaborative & Content Filtering)

Item-based Recommendation Engine built on customer order history and product category similarity.
Supports top-N product recommendations for existing customers or given product IDs.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.utils.helpers import save_model, load_model, logger
from src.data_processing.etl_pipeline import build_master_dataset


class ProductRecommenderModel:
    def __init__(self):
        self.popular_products = []
        self.product_catalog = {}

    def train(self, master_df: pd.DataFrame = None) -> dict:
        """Builds similarity matrices and popularity rankings."""
        if master_df is None:
            master_df = build_master_dataset()

        df = master_df.copy()

        # Product popularity & metadata
        prod_meta = df.groupby("primary_product_id").agg(
            category=("product_category_name", "first"),
            avg_price=("total_order_value", "mean"),
            total_orders=("order_id", "count"),
            avg_rating=("review_score", "mean")
        ).reset_index()

        popular = prod_meta.sort_values(by=["total_orders", "avg_rating"], ascending=False)
        self.popular_products = popular.head(20).to_dict(orient="records")

        # Build Customer-Product matrix for Item-Item Similarity
        # Take top 500 active products for matrix computation efficiency
        top_products = prod_meta.sort_values(by="total_orders", ascending=False)["primary_product_id"].head(500).tolist()
        df_filtered = df[df["primary_product_id"].isin(top_products)]

        user_item_matrix = df_filtered.pivot_table(
            index="customer_unique_id",
            columns="primary_product_id",
            values="num_items",
            aggfunc="sum",
            fill_value=0
        )

        if not user_item_matrix.empty and user_item_matrix.shape[1] > 1:
            item_sim = cosine_similarity(user_item_matrix.T)
            item_sim_df = pd.DataFrame(
                item_sim,
                index=user_item_matrix.columns,
                columns=user_item_matrix.columns
            )
        else:
            item_sim_df = pd.DataFrame()

        artifact = {
            "popular_products": self.popular_products,
            "product_catalog": prod_meta.set_index("primary_product_id").to_dict(orient="index"),
            "item_sim_df": item_sim_df
        }

        save_model(artifact, "recommendation_system.pkl")
        logger.info("Recommendation System model trained and saved.")
        return artifact

    def recommend(self, product_id: str = None, category: str = None, top_n: int = 5) -> list:
        """Returns top_n product recommendations."""
        artifact = load_model("recommendation_system.pkl")
        if artifact is None:
            artifact = self.train()

        item_sim_df = artifact.get("item_sim_df", pd.DataFrame())
        catalog = artifact.get("product_catalog", {})
        popular = artifact.get("popular_products", [])

        recommendations = []

        if product_id and not item_sim_df.empty and product_id in item_sim_df.index:
            similar_scores = item_sim_df[product_id].sort_values(ascending=False)
            similar_ids = [pid for pid in similar_scores.index if pid != product_id][:top_n]
            for pid in similar_ids:
                meta = catalog.get(pid, {})
                recommendations.append({
                    "product_id": pid,
                    "category": meta.get("category", "General"),
                    "score": float(np.round(similar_scores[pid] * 100, 1)),
                    "price": float(np.round(meta.get("avg_price", 49.99), 2)),
                    "recommendation_type": "Similar Product"
                })

        # Category or Popularity fallback
        if len(recommendations) < top_n:
            needed = top_n - len(recommendations)
            existing_ids = {r["product_id"] for r in recommendations}
            if product_id:
                existing_ids.add(product_id)

            for item in popular:
                pid = item["primary_product_id"]
                if pid not in existing_ids:
                    recommendations.append({
                        "product_id": pid,
                        "category": item.get("category", "Best Seller"),
                        "score": 95.0 - len(recommendations) * 2,
                        "price": float(np.round(item.get("avg_price", 59.99), 2)),
                        "recommendation_type": "Top Seller"
                    })
                    if len(recommendations) >= top_n:
                        break

        return recommendations[:top_n]


if __name__ == "__main__":
    model = ProductRecommenderModel()
    res = model.train()
    print("Sample recommendations:", model.recommend(top_n=3))
