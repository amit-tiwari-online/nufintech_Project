"""
PnL Metrics
===========

This module calculates PnL improvement metrics by comparing
original vs filtered (model-predicted) trading performance.
"""

import numpy as np
import pandas as pd
from typing import Dict

from ..config import TARGET_COL


def calculate_pnl_metrics(
    df_original: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict:
    """
    Calculate PnL improvement metrics.

    This function compares:
    - Original performance (all trades)
    - Filtered performance (keep only predicted wins, y_pred==0)

    Metrics include:
    - Total PnL (original vs filtered)
    - Win/loss rates
    - Average win/loss sizes
    - Sharpe ratio
    - Trade retention %
    - Loss reduction %
    - Win retention %
    - PnL improvement %

    Args:
        df_original: Original DataFrame with PnL column
        y_true: True labels
        y_pred: Predicted labels (0=win, 1=loss)
        y_proba: Predicted probabilities

    Returns:
        Dictionary with PnL metrics
    """
    pnl_metrics = {}

    # ============================================================
    # ORIGINAL PERFORMANCE (all trades)
    # ============================================================
    total_trades = len(df_original)
    actual_pnl = df_original[TARGET_COL].values

    pnl_metrics['total_trades'] = total_trades
    pnl_metrics['original_total_pnl'] = float(actual_pnl.sum())
    pnl_metrics['original_avg_pnl'] = float(actual_pnl.mean())
    pnl_metrics['original_win_rate'] = float((actual_pnl > 0).mean())
    pnl_metrics['original_loss_rate'] = float((actual_pnl < 0).mean())

    pnl_metrics['original_avg_win'] = (
        float(actual_pnl[actual_pnl > 0].mean())
        if (actual_pnl > 0).any() else 0
    )
    pnl_metrics['original_avg_loss'] = (
        float(actual_pnl[actual_pnl < 0].mean())
        if (actual_pnl < 0).any() else 0
    )

    # Sharpe ratio = mean / std
    if len(actual_pnl) > 1:
        pnl_metrics['original_sharpe'] = (
            float(actual_pnl.mean() / actual_pnl.std())
            if actual_pnl.std() > 0 else 0
        )
    else:
        pnl_metrics['original_sharpe'] = 0

    # ============================================================
    # FILTERED PERFORMANCE (keep predicted wins only)
    # ============================================================
    keep_mask = (y_pred == 0)  # Keep trades predicted as wins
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

        pnl_metrics['filtered_avg_win'] = (
            float(filtered_pnl[filtered_pnl > 0].mean())
            if (filtered_pnl > 0).any() else 0
        )
        pnl_metrics['filtered_avg_loss'] = (
            float(filtered_pnl[filtered_pnl < 0].mean())
            if (filtered_pnl < 0).any() else 0
        )

        if len(filtered_pnl) > 1:
            pnl_metrics['filtered_sharpe'] = (
                float(filtered_pnl.mean() / filtered_pnl.std())
                if filtered_pnl.std() > 0 else 0
            )
        else:
            pnl_metrics['filtered_sharpe'] = 0
    else:
        # No trades kept
        pnl_metrics['filtered_total_pnl'] = 0
        pnl_metrics['filtered_avg_pnl'] = 0
        pnl_metrics['filtered_win_rate'] = 0
        pnl_metrics['filtered_loss_rate'] = 0
        pnl_metrics['filtered_avg_win'] = 0
        pnl_metrics['filtered_avg_loss'] = 0
        pnl_metrics['filtered_sharpe'] = 0

    # ============================================================
    # IMPROVEMENT METRICS
    # ============================================================

    # Loss reduction
    actual_losses = (actual_pnl < 0).sum()
    filtered_losses = (filtered_pnl < 0).sum()
    pnl_metrics['losses_avoided'] = int(actual_losses - filtered_losses)
    pnl_metrics['loss_reduction_pct'] = (
        float((actual_losses - filtered_losses) / actual_losses * 100)
        if actual_losses > 0 else 0
    )

    # Win retention
    actual_wins = (actual_pnl > 0).sum()
    filtered_wins = (filtered_pnl > 0).sum()
    pnl_metrics['wins_kept'] = int(filtered_wins)
    pnl_metrics['win_retention_pct'] = (
        float(filtered_wins / actual_wins * 100)
        if actual_wins > 0 else 0
    )

    # PnL improvement
    pnl_metrics['pnl_improvement'] = float(
        pnl_metrics['filtered_total_pnl'] - pnl_metrics['original_total_pnl']
    )
    pnl_metrics['pnl_improvement_pct'] = (
        float((pnl_metrics['filtered_total_pnl'] / pnl_metrics['original_total_pnl'] - 1) * 100)
        if pnl_metrics['original_total_pnl'] != 0 else 0
    )

    # Sharpe improvement
    pnl_metrics['sharpe_improvement'] = float(
        pnl_metrics['filtered_sharpe'] - pnl_metrics['original_sharpe']
    )

    return pnl_metrics
