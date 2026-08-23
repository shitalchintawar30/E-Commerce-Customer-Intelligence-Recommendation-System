"""
Module 1: Customer Segmentation Model (Unsupervised Clustering)

Applies K-Means clustering on normalized RFM features to discover
behavioral customer segments. Serializes trained artifacts to models/customer_segmentation.pkl.
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from src.utils.helpers import save_model, load_model, logger
from src.feature_engineering.rfm_analytics import compute_rfm_metrics


class CustomerSegmentationModel:
    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.cluster_names = {
            0: "Champions",
            1: "Loyal High-Value",
            2: "Potential Loyalists",
            3: "At Risk Customers",
            4: "Lost / Dormant"
        }
        self.is_fitted = False

    def _preprocess_features(self, df: pd.DataFrame) -> np.ndarray:
        """Applies log transform and standardization to Recency, Frequency, Monetary."""
        X = df[["recency", "frequency", "monetary"]].copy()
        # Handle zeros/negative values with log1p
        X["log_R"] = np.log1p(X["recency"])
        X["log_F"] = np.log1p(X["frequency"])
        X["log_M"] = np.log1p(X["monetary"])
        features = X[["log_R", "log_F", "log_M"]].values
        return features

    def train(self, rfm_df: pd.DataFrame = None) -> dict:
        """Fits scaler and K-Means model on RFM dataset."""
        if rfm_df is None:
            rfm_df = compute_rfm_metrics()

        features = self._preprocess_features(rfm_df)
        scaled_features = self.scaler.fit_transform(features)
        
        clusters = self.kmeans.fit_predict(scaled_features)
        self.is_fitted = True

        # Calculate evaluation metrics
        sample_size = min(10000, len(scaled_features))
        sil_score = silhouette_score(scaled_features[:sample_size], clusters[:sample_size])
        inertia = self.kmeans.inertia_

        # Map cluster profiles to align 0..4 logically by monetary/recency
        cluster_means = rfm_df.groupby(clusters)[["recency", "monetary"]].mean()
        # Sort cluster indices by monetary value descending
        sorted_indices = cluster_means.sort_values(by="monetary", ascending=False).index.tolist()
        
        self.cluster_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        
        rfm_df["cluster"] = [self.cluster_mapping[c] for c in clusters]
        rfm_df["cluster_name"] = rfm_df["cluster"].map(self.cluster_names)

        artifact = {
            "scaler": self.scaler,
            "kmeans": self.kmeans,
            "cluster_mapping": self.cluster_mapping,
            "cluster_names": self.cluster_names,
            "silhouette_score": float(sil_score),
            "inertia": float(inertia)
        }
        
        save_model(artifact, "customer_segmentation.pkl")
        logger.info(f"Customer Segmentation model trained. Silhouette Score: {sil_score:.4f}")
        return artifact

    def predict(self, recency: float, frequency: float, monetary: float) -> dict:
        """Predicts cluster and segment name for a given RFM profile."""
        artifact = load_model("customer_segmentation.pkl")
        if artifact is None and not self.is_fitted:
            self.train()
            artifact = load_model("customer_segmentation.pkl")

        scaler = artifact["scaler"]
        kmeans = artifact["kmeans"]
        mapping = artifact["cluster_mapping"]
        names = artifact["cluster_names"]

        log_r = np.log1p(recency)
        log_f = np.log1p(frequency)
        log_m = np.log1p(monetary)
        
        feat = np.array([[log_r, log_f, log_m]])
        scaled = scaler.transform(feat)
        raw_cluster = kmeans.predict(scaled)[0]
        mapped_cluster = mapping.get(raw_cluster, raw_cluster)
        segment_name = names.get(mapped_cluster, f"Cluster {mapped_cluster}")

        return {
            "cluster_id": int(mapped_cluster),
            "segment_name": segment_name,
            "inputs": {"recency": recency, "frequency": frequency, "monetary": monetary}
        }


if __name__ == "__main__":
    model = CustomerSegmentationModel()
    res = model.train()
    print("Train completed. Sample prediction:", model.predict(15, 3, 450.0))
