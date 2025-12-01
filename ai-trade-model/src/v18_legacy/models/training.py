"""
Model Training
==============

This module handles Random Forest training and threshold optimization.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve

from ..config import RF_PARAMS


def fit_rf(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """
    Train Random Forest classifier with regularization.

    Args:
        X: Feature DataFrame
        y: Label Series

    Returns:
        Trained RandomForestClassifier
    """
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X, y)
    return model


def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Find optimal probability threshold using Youden's J statistic.

    Youden's J = TPR - FPR (maximized)

    This finds the threshold that maximizes the difference between
    true positive rate and false positive rate.

    Args:
        y_true: True labels
        proba: Predicted probabilities

    Returns:
        Optimal probability threshold
    """
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    return float(thresholds[optimal_idx])
