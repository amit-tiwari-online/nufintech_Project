"""
XGBoost model training.
"""

import pandas as pd
import numpy as np
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    params: Optional[Dict] = None,
    early_stopping_rounds: int = 50,
    random_state: int = 42
):
    """
    Train XGBoost classifier with optional early stopping.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (for early stopping)
        y_val: Validation labels (for early stopping)
        params: Model hyperparameters
        early_stopping_rounds: Early stopping patience
        random_state: Random seed

    Returns:
        Trained XGBoost model

    Example:
        >>> model = train_xgboost(X_train, y_train, X_val, y_val)
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not installed. Run: pip install xgboost")

    if params is None:
        params = {
            'max_depth': 8,
            'learning_rate': 0.01,
            'n_estimators': 1000,
            'objective': 'binary:logistic',
            'booster': 'gbtree',
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 20,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': random_state,
            'n_jobs': -1
        }

    logger.info("Training XGBoost with params:")
    for key, value in params.items():
        logger.info(f"  {key}: {value}")

    # Prepare eval set for early stopping
    eval_set = []
    if X_val is not None and y_val is not None:
        eval_set = [(X_val, y_val)]
        logger.info(f"Using validation set for early stopping (patience={early_stopping_rounds})")

    model = xgb.XGBClassifier(**params)

    if eval_set:
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=True
        )
    else:
        model.fit(X_train, y_train)

    logger.info("Training complete")

    return model
