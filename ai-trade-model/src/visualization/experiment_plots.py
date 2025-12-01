"""
Experiment Visualization Module
================================

Provides plotting functions for experiment artifacts:
- Confusion matrices
- ROC curves
- Feature importance plots
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay
from pathlib import Path


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          labels: list, title: str, save_path: str) -> None:
    """
    Plot and save confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels for display
        title: Plot title
        save_path: Path to save the plot

    Example:
        >>> plot_confusion_matrix(y_test, y_pred, ['Win', 'Loss'],
        ...                       'Confusion Matrix', 'cm.png')
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {save_path}")


def plot_roc_curve(y_true: np.ndarray, proba: np.ndarray,
                   title: str, save_path: str) -> None:
    """
    Plot and save ROC curve.

    Args:
        y_true: True labels
        proba: Predicted probabilities for positive class
        title: Plot title
        save_path: Path to save the plot

    Example:
        >>> plot_roc_curve(y_test, y_proba, 'ROC Curve', 'roc.png')
    """
    fpr, tpr, _ = roc_curve(y_true, proba)
    roc_auc = roc_auc_score(y_true, proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {save_path}")


def plot_feature_importance(importances: pd.Series, title: str,
                            save_path: str, top_n: int = 30) -> None:
    """
    Plot top N feature importances.

    Args:
        importances: Series with feature names as index and importance values
        title: Plot title
        save_path: Path to save the plot
        top_n: Number of top features to display

    Example:
        >>> importances = pd.Series(model.feature_importances_, index=feature_names)
        >>> plot_feature_importance(importances, 'Feature Importance', 'fi.png')
    """
    top_features = importances.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(top_features))))
    ax.barh(range(len(top_features)), top_features.values, alpha=0.8)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features.index, fontsize=9)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {save_path}")


def plot_pnl_comparison(pnl_metrics: dict, title: str, save_path: str) -> None:
    """
    Plot PnL comparison between original and filtered strategies.

    Args:
        pnl_metrics: Dictionary with PnL metrics
        title: Plot title
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Total PnL comparison
    ax = axes[0, 0]
    categories = ['Original', 'Filtered']
    values = [pnl_metrics['original_total_pnl'], pnl_metrics['filtered_total_pnl']]
    colors = ['#d62728' if v < 0 else '#2ca02c' for v in values]
    ax.bar(categories, values, color=colors, alpha=0.7)
    ax.set_ylabel('Total PnL', fontsize=11)
    ax.set_title('Total PnL Comparison', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.grid(axis='y', alpha=0.3)

    # 2. Win/Loss rates
    ax = axes[0, 1]
    x = np.arange(2)
    width = 0.35
    ax.bar(x - width/2, [pnl_metrics['original_win_rate'] * 100, pnl_metrics['original_loss_rate'] * 100],
           width, label='Original', alpha=0.7)
    ax.bar(x + width/2, [pnl_metrics['filtered_win_rate'] * 100, pnl_metrics['filtered_loss_rate'] * 100],
           width, label='Filtered', alpha=0.7)
    ax.set_ylabel('Rate (%)', fontsize=11)
    ax.set_title('Win/Loss Rates', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Win Rate', 'Loss Rate'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 3. Average Win/Loss
    ax = axes[1, 0]
    x = np.arange(2)
    ax.bar(x - width/2, [pnl_metrics['original_avg_win'], pnl_metrics['original_avg_loss']],
           width, label='Original', alpha=0.7)
    ax.bar(x + width/2, [pnl_metrics['filtered_avg_win'], pnl_metrics['filtered_avg_loss']],
           width, label='Filtered', alpha=0.7)
    ax.set_ylabel('Average PnL', fontsize=11)
    ax.set_title('Average Win/Loss', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Avg Win', 'Avg Loss'])
    ax.legend()
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.grid(axis='y', alpha=0.3)

    # 4. Sharpe Ratio
    ax = axes[1, 1]
    categories = ['Original', 'Filtered']
    values = [pnl_metrics['original_sharpe'], pnl_metrics['filtered_sharpe']]
    colors = ['#1f77b4', '#ff7f0e']
    ax.bar(categories, values, color=colors, alpha=0.7)
    ax.set_ylabel('Sharpe Ratio', fontsize=11)
    ax.set_title('Sharpe Ratio Comparison', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.grid(axis='y', alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {save_path}")


def save_metrics_to_csv(metrics: dict, csv_path: str) -> None:
    """
    Save metrics dictionary to CSV file.

    Args:
        metrics: Dictionary with metrics
        csv_path: Path to save CSV

    Example:
        >>> save_metrics_to_csv({'auc_roc': 0.69, 'accuracy': 0.61}, 'metrics.csv')
    """
    df = pd.DataFrame([metrics])
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] {csv_path}")


def save_labeled_data(df: pd.DataFrame, y_true: np.ndarray,
                      y_pred: np.ndarray, y_proba: np.ndarray,
                      save_path: str) -> None:
    """
    Save dataframe with predictions and labels.

    Args:
        df: Original dataframe
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        save_path: Path to save CSV
    """
    df_labeled = df.copy()
    df_labeled['y_true'] = y_true
    df_labeled['y_pred'] = y_pred
    df_labeled['y_proba'] = y_proba
    df_labeled['correct'] = (y_true == y_pred).astype(int)

    df_labeled.to_csv(save_path, index=False)
    print(f"[SAVED] {save_path}")


def ensure_dir(directory: str) -> None:
    """Create directory if it doesn't exist."""
    Path(directory).mkdir(parents=True, exist_ok=True)
