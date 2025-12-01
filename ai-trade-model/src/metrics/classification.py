"""
Classification Metrics
======================

This module calculates comprehensive classification performance metrics.
"""

import numpy as np
from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    precision_recall_curve,
    auc as auc_score,
    log_loss,
    brier_score_loss,
)


def calculate_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict:
    """
    Calculate all classification metrics.

    Metrics included:
    - Accuracy & Balanced Accuracy
    - Precision, Recall, F1, F2
    - Confusion matrix components (TP, TN, FP, FN)
    - Specificity, NPV
    - MCC (Matthews Correlation Coefficient)
    - Cohen's Kappa
    - AUC-ROC
    - AUC-PR (Precision-Recall)
    - Log Loss
    - Brier Score

    Args:
        y_true: True labels
        y_pred: Predicted labels (binary)
        y_proba: Predicted probabilities (for positive class)

    Returns:
        Dictionary with all classification metrics
    """
    metrics = {}

    # ============================================================
    # BASIC METRICS
    # ============================================================
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)

    # ============================================================
    # CLASS-SPECIFIC METRICS
    # ============================================================
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    metrics['f2_score'] = fbeta_score(y_true, y_pred, beta=2, zero_division=0)

    # ============================================================
    # CONFUSION MATRIX DERIVED
    # ============================================================
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives'] = int(tp)

    # Specificity = TN / (TN + FP)
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

    # NPV (Negative Predictive Value) = TN / (TN + FN)
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0

    # ============================================================
    # ADVANCED METRICS
    # ============================================================
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

    # ============================================================
    # PROBABILISTIC METRICS
    # ============================================================
    metrics['auc_roc'] = roc_auc_score(y_true, y_proba)

    # Precision-Recall AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    metrics['auc_pr'] = auc_score(recall_curve, precision_curve)

    metrics['log_loss'] = log_loss(y_true, y_proba)
    metrics['brier_score'] = brier_score_loss(y_true, y_proba)

    return metrics
