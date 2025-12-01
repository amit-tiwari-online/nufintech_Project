"""
Evaluation metrics for classification models.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, classification_report,
    average_precision_score, matthews_corrcoef, cohen_kappa_score,
    log_loss, brier_score_loss
)
from typing import Dict
import logging

logger = logging.getLogger(__name__)


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for positive class)

    Returns:
        Dictionary of metric names and values

    Example:
        >>> metrics = calculate_classification_metrics(y_test, y_pred, y_proba)
        >>> print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    """
    metrics = {}

    # AUC metrics
    metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
    metrics['auc_pr'] = average_precision_score(y_true, y_proba)

    # Classification metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)

    # Additional metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value

    # Statistical metrics
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

    # Probability-based metrics
    metrics['log_loss'] = log_loss(y_true, y_proba)
    metrics['brier_score'] = brier_score_loss(y_true, y_proba)

    # Confusion matrix components
    metrics['true_positives'] = int(tp)
    metrics['false_positives'] = int(fp)
    metrics['true_negatives'] = int(tn)
    metrics['false_negatives'] = int(fn)

    logger.info("Classification metrics calculated")
    logger.info(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    logger.info(f"  F1: {metrics['f1']:.4f}")

    return metrics


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Calculate all metrics (alias for calculate_classification_metrics).
    """
    return calculate_classification_metrics(y_true, y_pred, y_proba)


def print_metrics_report(metrics: Dict[str, float]) -> None:
    """
    Print formatted metrics report.

    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "=" * 60)
    print("CLASSIFICATION METRICS REPORT")
    print("=" * 60)

    print("\nAUC Metrics:")
    print(f"  AUC-ROC:        {metrics['auc_roc']:.4f}")
    print(f"  AUC-PR:         {metrics['auc_pr']:.4f}")

    print("\nClassification Metrics:")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  Precision:      {metrics['precision']:.4f}")
    print(f"  Recall:         {metrics['recall']:.4f}")
    print(f"  F1 Score:       {metrics['f1']:.4f}")
    print(f"  Specificity:    {metrics['specificity']:.4f}")
    print(f"  NPV:            {metrics['npv']:.4f}")

    print("\nStatistical Metrics:")
    print(f"  MCC:            {metrics['mcc']:.4f}")
    print(f"  Cohen's Kappa:  {metrics['cohen_kappa']:.4f}")

    print("\nProbability Metrics:")
    print(f"  Log Loss:       {metrics['log_loss']:.4f}")
    print(f"  Brier Score:    {metrics['brier_score']:.4f}")

    print("\nConfusion Matrix:")
    print(f"  TP: {metrics['true_positives']:>6}  FP: {metrics['false_positives']:>6}")
    print(f"  FN: {metrics['false_negatives']:>6}  TN: {metrics['true_negatives']:>6}")

    print("=" * 60 + "\n")


def youden_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Calculate optimal threshold using Youden's J statistic.

    Youden's J = Sensitivity + Specificity - 1

    Args:
        y_true: True labels
        y_proba: Predicted probabilities

    Returns:
        Optimal threshold value

    Example:
        >>> threshold = youden_threshold(y_test, y_proba)
        >>> y_pred = (y_proba >= threshold).astype(int)
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]

    logger.info(f"Optimal threshold (Youden): {optimal_threshold:.4f}")

    return optimal_threshold
