"""
Threshold Optimization Module
==============================

This module provides threshold optimization for binary classification.
Uses Youden's J statistic to find the optimal decision boundary.
"""

import numpy as np
from sklearn.metrics import roc_curve


def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Choose probability threshold that maximizes Youden's J statistic.

    Youden's J = TPR - FPR = Sensitivity + Specificity - 1

    This finds the optimal decision boundary that maximizes the
    difference between true positive rate and false positive rate.

    Args:
        y_true: True binary labels
        proba: Predicted probabilities for positive class

    Returns:
        Optimal threshold value

    Example:
        >>> y_true = np.array([0, 0, 1, 1])
        >>> y_proba = np.array([0.1, 0.4, 0.35, 0.8])
        >>> threshold = youden_threshold(y_true, y_proba)
        >>> y_pred = (y_proba >= threshold).astype(int)
    """
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j_scores = tpr - fpr  # Youden's J statistic
    optimal_idx = int(np.argmax(j_scores))
    return float(thresholds[optimal_idx])


def apply_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    """
    Apply threshold to probabilities to get binary predictions.

    Args:
        proba: Predicted probabilities
        threshold: Decision threshold

    Returns:
        Binary predictions (0 or 1)
    """
    return (proba >= threshold).astype(int)


def find_threshold_for_target_metric(y_true: np.ndarray, proba: np.ndarray,
                                     target_recall: float = None,
                                     target_precision: float = None) -> float:
    """
    Find threshold to achieve target recall or precision.

    Args:
        y_true: True binary labels
        proba: Predicted probabilities
        target_recall: Target recall (sensitivity) if specified
        target_precision: Target precision if specified

    Returns:
        Threshold value closest to target metric

    Note:
        Only one of target_recall or target_precision should be specified.
    """
    from sklearn.metrics import precision_recall_curve

    if target_recall is not None and target_precision is not None:
        raise ValueError("Specify only one of target_recall or target_precision")

    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    if target_recall is not None:
        # Find threshold closest to target recall
        idx = np.argmin(np.abs(recall - target_recall))
        return float(thresholds[min(idx, len(thresholds) - 1)])

    elif target_precision is not None:
        # Find threshold closest to target precision
        idx = np.argmin(np.abs(precision - target_precision))
        return float(thresholds[min(idx, len(thresholds) - 1)])

    else:
        raise ValueError("Must specify either target_recall or target_precision")
