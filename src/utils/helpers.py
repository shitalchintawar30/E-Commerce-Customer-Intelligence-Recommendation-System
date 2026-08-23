"""
Utility functions for logging, metric calculation, model serialization, and data formatting.
"""

import os
import joblib
import numpy as np
import pandas as pd
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("industry_ml")


def get_project_root() -> str:
    """Returns the absolute root directory of the project."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def save_model(model_obj, model_name: str) -> str:
    """Saves a trained model artifact into the models/ directory."""
    root = get_project_root()
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    filepath = os.path.join(models_dir, model_name)
    joblib.dump(model_obj, filepath)
    logger.info(f"Model saved successfully to {filepath}")
    return filepath


def load_model(model_name: str):
    """Loads a model artifact from the models/ directory."""
    root = get_project_root()
    filepath = os.path.join(root, "models", model_name)
    if not os.path.exists(filepath):
        logger.warning(f"Model file {filepath} does not exist.")
        return None
    model_obj = joblib.load(filepath)
    logger.info(f"Loaded model from {filepath}")
    return model_obj


def format_currency(value: float) -> str:
    """Formats numeric value to currency string USD ($)."""
    return f"${value:,.2f}"


def format_percentage(value: float) -> str:
    """Formats float ratio to percentage string."""
    return f"{value * 100:.1f}%"
