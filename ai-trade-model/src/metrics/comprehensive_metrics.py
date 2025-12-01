"""
Comprehensive Metrics Module
=============================

This module provides complete evaluation metrics for trade prediction models:
- Classification metrics (AUC-ROC, F1, MCC, etc.)
- PnL metrics (profit/loss improvement, Sharpe ratio, etc.)
- Combined reporting
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc as auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    cohen_kappa_score,
    log_loss,
    brier_score_loss,
    confusion_matrix
)
from typing import Dict, Any
from ..config import TARGET_COL


def calculate_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """
    Calculate all classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities for positive class

    Returns:
        Dictionary with all classification metrics
    """
    metrics = {}

    # Basic metrics
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))

    # Class-specific metrics
    metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics['f1_score'] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics['f2_score'] = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))

    # Confusion matrix derived
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives'] = int(tp)
    metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    metrics['npv'] = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    # Advanced metrics
    metrics['mcc'] = float(matthews_corrcoef(y_true, y_pred))
    metrics['cohen_kappa'] = float(cohen_kappa_score(y_true, y_pred))

    # Probabilistic metrics
    metrics['auc_roc'] = float(roc_auc_score(y_true, y_proba))

    # Precision-Recall AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    metrics['auc_pr'] = float(auc_score(recall_curve, precision_curve))

    metrics['log_loss'] = float(log_loss(y_true, y_proba))
    metrics['brier_score'] = float(brier_score_loss(y_true, y_proba))

    return metrics


def calculate_pnl_metrics(df_original: pd.DataFrame, y_true: np.ndarray,
                          y_pred: np.ndarray, y_proba: np.ndarray,
                          target_col: str = TARGET_COL) -> Dict[str, Any]:
    """
    Calculate PnL improvement metrics.

    This function evaluates how well the model improves profitability by:
    - Comparing original vs filtered PnL
    - Measuring loss reduction
    - Measuring win retention
    - Calculating Sharpe ratio improvement

    Args:
        df_original: Original dataframe with PnL column
        y_true: True labels (not used directly, kept for consistency)
        y_pred: Predicted labels (0=keep/win, 1=remove/loss)
        y_proba: Predicted probabilities (not used, kept for consistency)
        target_col: Name of PnL column

    Returns:
        Dictionary with PnL improvement metrics
    """
    pnl_metrics = {}

    # Original performance
    total_trades = len(df_original)
    actual_pnl = df_original[target_col].values

    pnl_metrics['total_trades'] = int(total_trades)
    pnl_metrics['original_total_pnl'] = float(actual_pnl.sum())
    pnl_metrics['original_avg_pnl'] = float(actual_pnl.mean())
    pnl_metrics['original_win_rate'] = float((actual_pnl > 0).mean())
    pnl_metrics['original_loss_rate'] = float((actual_pnl < 0).mean())
    pnl_metrics['original_avg_win'] = float(actual_pnl[actual_pnl > 0].mean()) if (actual_pnl > 0).any() else 0.0
    pnl_metrics['original_avg_loss'] = float(actual_pnl[actual_pnl < 0].mean()) if (actual_pnl < 0).any() else 0.0

    # Calculate Sharpe if enough data
    if len(actual_pnl) > 1 and actual_pnl.std() > 0:
        pnl_metrics['original_sharpe'] = float(actual_pnl.mean() / actual_pnl.std())
    else:
        pnl_metrics['original_sharpe'] = 0.0

    # Filtered performance (keep predicted wins only)
    keep_mask = (y_pred == 0)
    filtered_pnl = actual_pnl[keep_mask]

    pnl_metrics['trades_kept'] = int(keep_mask.sum())
    pnl_metrics['trades_kept_pct'] = float(keep_mask.mean() * 100)
    pnl_metrics['trades_removed'] = int((~keep_mask).sum())
    pnl_metrics['trades_removed_pct'] = float((~keep_mask).mean() * 100)

    if len(filtered_pnl) > 0:
        pnl_metrics['filtered_total_pnl'] = float(filtered_pnl.sum())
        pnl_metrics['filtered_avg_pnl'] = float(filtered_pnl.mean())
        pnl_metrics['filtered_win_rate'] = float((filtered_pnl > 0).mean())
        pnl_metrics['filtered_loss_rate'] = float((filtered_pnl < 0).mean())
        pnl_metrics['filtered_avg_win'] = float(filtered_pnl[filtered_pnl > 0].mean()) if (filtered_pnl > 0).any() else 0.0
        pnl_metrics['filtered_avg_loss'] = float(filtered_pnl[filtered_pnl < 0].mean()) if (filtered_pnl < 0).any() else 0.0

        if len(filtered_pnl) > 1 and filtered_pnl.std() > 0:
            pnl_metrics['filtered_sharpe'] = float(filtered_pnl.mean() / filtered_pnl.std())
        else:
            pnl_metrics['filtered_sharpe'] = 0.0
    else:
        pnl_metrics['filtered_total_pnl'] = 0.0
        pnl_metrics['filtered_avg_pnl'] = 0.0
        pnl_metrics['filtered_win_rate'] = 0.0
        pnl_metrics['filtered_loss_rate'] = 0.0
        pnl_metrics['filtered_avg_win'] = 0.0
        pnl_metrics['filtered_avg_loss'] = 0.0
        pnl_metrics['filtered_sharpe'] = 0.0

    # Improvement metrics
    actual_losses = (actual_pnl < 0).sum()
    filtered_losses = (filtered_pnl < 0).sum()
    pnl_metrics['losses_avoided'] = int(actual_losses - filtered_losses)
    pnl_metrics['loss_reduction_pct'] = float((actual_losses - filtered_losses) / actual_losses * 100) if actual_losses > 0 else 0.0

    actual_wins = (actual_pnl > 0).sum()
    filtered_wins = (filtered_pnl > 0).sum()
    pnl_metrics['wins_kept'] = int(filtered_wins)
    pnl_metrics['win_retention_pct'] = float(filtered_wins / actual_wins * 100) if actual_wins > 0 else 0.0

    pnl_metrics['pnl_improvement'] = float(pnl_metrics['filtered_total_pnl'] - pnl_metrics['original_total_pnl'])
    if pnl_metrics['original_total_pnl'] != 0:
        pnl_metrics['pnl_improvement_pct'] = float((pnl_metrics['filtered_total_pnl'] / pnl_metrics['original_total_pnl'] - 1) * 100)
    else:
        pnl_metrics['pnl_improvement_pct'] = 0.0

    pnl_metrics['sharpe_improvement'] = float(pnl_metrics['filtered_sharpe'] - pnl_metrics['original_sharpe'])

    return pnl_metrics


def calculate_all_metrics(df_original: pd.DataFrame, y_true: np.ndarray,
                          y_pred: np.ndarray, y_proba: np.ndarray,
                          target_col: str = TARGET_COL) -> Dict[str, Any]:
    """
    Calculate both classification and PnL metrics.

    Args:
        df_original: Original dataframe with PnL column
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        target_col: Name of PnL column

    Returns:
        Combined dictionary with all metrics
    """
    # Classification metrics
    classification_metrics = calculate_comprehensive_metrics(y_true, y_pred, y_proba)

    # PnL metrics
    pnl_metrics = calculate_pnl_metrics(df_original, y_true, y_pred, y_proba, target_col)

    # Combine
    all_metrics = {**classification_metrics, **pnl_metrics}

    return all_metrics
