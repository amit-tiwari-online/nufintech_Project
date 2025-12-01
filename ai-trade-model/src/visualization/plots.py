"""
Visualization Functions
=======================

This module contains all plotting functions for model evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score

from ..config import TOP_N_PLOT


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    """
    Plot and save confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels for display
        title: Plot title
        save_path: Path to save figure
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


def plot_roc_curve(y_true, proba, title, save_path):
    """
    Plot and save ROC curve.

    Args:
        y_true: True labels
        proba: Predicted probabilities
        title: Plot title
        save_path: Path to save figure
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


def plot_feature_importance(importances: pd.Series, title, save_path, top_n=TOP_N_PLOT):
    """
    Plot top N feature importances.

    Args:
        importances: Series with feature importances (index=feature names, values=importance)
        title: Plot title
        save_path: Path to save figure
        top_n: Number of top features to plot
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
