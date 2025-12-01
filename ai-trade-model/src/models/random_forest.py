"""
Random Forest model training.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict] = None,
    random_state: int = 42
) -> RandomForestClassifier:
    """
    Train Random Forest classifier.

    Args:
        X_train: Training features
        y_train: Training labels
        params: Model hyperparameters
        random_state: Random seed for reproducibility

    Returns:
        Trained RandomForestClassifier

    Example:
        >>> model = train_random_forest(X_train, y_train)
        >>> y_pred = model.predict(X_test)
    """
    if params is None:
        params = {
            'n_estimators': 600,
            'max_depth': 8,
            'min_samples_split': 10,
            'min_samples_leaf': 20,
            'max_features': 0.25,
            'class_weight': 'balanced',
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': 1
        }

    logger.info("Training Random Forest with params:")
    for key, value in params.items():
        logger.info(f"  {key}: {value}")

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    logger.info("Training complete")

    # Log feature importances
    if hasattr(model, 'feature_importances_'):
        top_features = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)

        logger.info("Top 10 features:")
        for _, row in top_features.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")

    return model
