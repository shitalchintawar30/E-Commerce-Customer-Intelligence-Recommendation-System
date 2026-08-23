"""
Module 5: Customer Review Sentiment Analysis Model (NLP)

Analyzes customer feedback messages and review ratings using VADER sentiment analysis
and TF-IDF text classification. Classifies comments into Positive, Neutral, Negative.
"""

import os
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.utils.helpers import save_model, load_model, logger
from src.data_processing.etl_pipeline import build_master_dataset


class ReviewSentimentModel:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        self.pipeline = None

    def train(self, master_df: pd.DataFrame = None) -> dict:
        """Trains TF-IDF + LogisticRegression sentiment model on customer reviews."""
        if master_df is None:
            master_df = build_master_dataset()

        df = master_df.dropna(subset=["review_comment_message"]).copy()
        
        def score_to_label(score):
            if score >= 4:
                return "Positive"
            elif score == 3:
                return "Neutral"
            else:
                return "Negative"

        df["sentiment_label"] = df["review_score"].apply(score_to_label)

        X = df["review_comment_message"].astype(str)
        y = df["sentiment_label"]

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500))
        ])

        self.pipeline.fit(X, y)
        acc = float(self.pipeline.score(X, y))

        sentiment_counts = df["sentiment_label"].value_counts(normalize=True).to_dict()

        artifact = {
            "pipeline": self.pipeline,
            "accuracy": acc,
            "sentiment_distribution": sentiment_counts
        }

        save_model(artifact, "sentiment_analysis.pkl")
        logger.info(f"Sentiment Analysis model trained. Accuracy: {acc:.4f}")
        return artifact

    def analyze(self, comment_text: str, rating: float = None) -> dict:
        """Analyzes a review message and returns sentiment score and category."""
        artifact = load_model("sentiment_analysis.pkl")
        if artifact is None or self.pipeline is None:
            artifact = self.train()

        vader_res = self.vader.polarity_scores(comment_text)
        compound = vader_res["compound"]

        if rating is not None:
            # Adjust score incorporating rating
            norm_rating = (rating - 3.0) / 2.0
            sentiment_score = float(np.round(0.6 * compound + 0.4 * norm_rating, 3))
        else:
            sentiment_score = float(np.round(compound, 3))

        if sentiment_score >= 0.2:
            sentiment_class = "Positive"
        elif sentiment_score <= -0.2:
            sentiment_class = "Negative"
        else:
            sentiment_class = "Neutral"

        model_pred = artifact["pipeline"].predict([comment_text])[0] if "pipeline" in artifact else sentiment_class

        return {
            "text": comment_text,
            "sentiment_score": sentiment_score,
            "sentiment": sentiment_class,
            "model_prediction": model_pred,
            "vader_scores": vader_res
        }


if __name__ == "__main__":
    model = ReviewSentimentModel()
    res = model.train()
    print("Sample sentiment analysis:", model.analyze("Excelente produto, chegou super rapido!", 5))
