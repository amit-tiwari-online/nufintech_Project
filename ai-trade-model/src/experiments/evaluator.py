"""
Experiment Evaluator Module
============================

Comprehensive evaluation and labeling of model predictions.
Generates detailed reports, plots, and labeled datasets.
"""

import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
from datetime import datetime

from ..metrics.comprehensive_metrics import calculate_comprehensive_metrics, calculate_pnl_metrics
from ..models.threshold import youden_threshold
from ..visualization.experiment_plots import (
    plot_confusion_matrix, plot_roc_curve, plot_pnl_comparison, ensure_dir
)
from .test_groups import TEST_GROUPS
from ..config import TARGET_COL


def evaluate_and_label(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test: pd.DataFrame,
    test_tickers: List[str],
    tag: str,
    out_dir: str,
    sector: str = "Unknown",
    run_timestamp: str = None
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Comprehensive evaluation + labeling.

    This function:
    1. Makes predictions with optimal threshold (Youden's J)
    2. Calculates all classification metrics
    3. Calculates all PnL metrics
    4. Generates detailed text report
    5. Saves confusion matrix and ROC curve plots
    6. Creates labeled DataFrame with predictions
    7. Saves all artifacts to output directory

    Args:
        model: Trained model with predict_proba method
        X_test: Test features
        y_test: Test labels
        df_test: Test raw data (for PnL analysis)
        test_tickers: List of tickers in test set
        tag: Test group tag (e.g., 'train_top3', 'temporal_test')
        out_dir: Output directory for artifacts
        sector: Sector name
        run_timestamp: Timestamp for this run

    Returns:
        Tuple of (metrics_dict, pnl_metrics_dict, labeled_df)

    Example:
        >>> metrics, pnl, labeled_df = evaluate_and_label(
        ...     model, X_test, y_test, df_test,
        ...     ['AAPL', 'MSFT'], 'train_top3', './output', 'Technology'
        ... )
    """
    ensure_dir(out_dir)

    if run_timestamp is None:
        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Predictions
    proba = model.predict_proba(X_test)[:, 1]
    pred_default = (proba >= 0.5).astype(int)

    # Optimal threshold using Youden's J statistic
    thr = youden_threshold(y_test.values, proba)
    pred_opt = (proba >= thr).astype(int)

    # Calculate comprehensive metrics
    metrics = calculate_comprehensive_metrics(y_test.values, pred_opt, proba)
    metrics['optimal_threshold'] = float(thr)
    metrics['test_size'] = len(y_test)
    metrics['test_group'] = tag
    metrics['sector'] = sector

    # Calculate PnL metrics
    pnl_metrics = calculate_pnl_metrics(df_test, y_test.values, pred_opt, proba, TARGET_COL)

    # Get test info
    test_info = TEST_GROUPS.get(tag, {'full': tag.upper(), 'description': ''})

    # Create comprehensive report
    report_lines = [
        "=" * 80,
        test_info['full'],
        "=" * 80,
        f"\n{test_info['description']}",
        f"\nSector: {sector}",
        f"Test Tickers: {', '.join(test_tickers) if test_tickers else 'All Available'}",
        f"Test Size: {len(y_test):,} trades",
        f"\n{'-' * 80}",
        "\nCLASSIFICATION METRICS:",
        f"  AUC-ROC:            {metrics['auc_roc']:.4f}",
        f"  AUC-PR:             {metrics['auc_pr']:.4f}",
        f"  Accuracy:           {metrics['accuracy']:.4f}",
        f"  Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}",
        f"  Precision:          {metrics['precision']:.4f}",
        f"  Recall:             {metrics['recall']:.4f}",
        f"  F1-Score:           {metrics['f1_score']:.4f}",
        f"  F2-Score:           {metrics['f2_score']:.4f}",
        f"  Specificity:        {metrics['specificity']:.4f}",
        f"  NPV:                {metrics['npv']:.4f}",
        f"  MCC:                {metrics['mcc']:.4f}",
        f"  Cohen's Kappa:      {metrics['cohen_kappa']:.4f}",
        f"  Log Loss:           {metrics['log_loss']:.4f}",
        f"  Brier Score:        {metrics['brier_score']:.4f}",
        f"\nOPTIMAL THRESHOLD (Youden): {thr:.4f}",
        f"\nCONFUSION MATRIX:",
        f"  True Negatives:  {metrics['true_negatives']:,}",
        f"  False Positives: {metrics['false_positives']:,}",
        f"  False Negatives: {metrics['false_negatives']:,}",
        f"  True Positives:  {metrics['true_positives']:,}",
        f"\n{'-' * 80}",
        "\nPNL ANALYSIS:",
        f"\nORIGINAL PERFORMANCE:",
        f"  Total Trades:     {pnl_metrics['total_trades']:,}",
        f"  Total PnL:        ${pnl_metrics['original_total_pnl']:,.2f}",
        f"  Average PnL:      ${pnl_metrics['original_avg_pnl']:.2f}",
        f"  Win Rate:         {pnl_metrics['original_win_rate']:.2%}",
        f"  Loss Rate:        {pnl_metrics['original_loss_rate']:.2%}",
        f"  Avg Win:          ${pnl_metrics['original_avg_win']:.2f}",
        f"  Avg Loss:         ${pnl_metrics['original_avg_loss']:.2f}",
        f"  Sharpe Ratio:     {pnl_metrics['original_sharpe']:.4f}",
        f"\nFILTERED PERFORMANCE (keeping predicted wins only):",
        f"  Trades Kept:      {pnl_metrics['trades_kept']:,} ({pnl_metrics['trades_kept_pct']:.1f}%)",
        f"  Trades Removed:   {pnl_metrics['trades_removed']:,} ({pnl_metrics['trades_removed_pct']:.1f}%)",
        f"  Total PnL:        ${pnl_metrics['filtered_total_pnl']:,.2f}",
        f"  Average PnL:      ${pnl_metrics['filtered_avg_pnl']:.2f}",
        f"  Win Rate:         {pnl_metrics['filtered_win_rate']:.2%}",
        f"  Loss Rate:        {pnl_metrics['filtered_loss_rate']:.2%}",
        f"  Avg Win:          ${pnl_metrics['filtered_avg_win']:.2f}",
        f"  Avg Loss:         ${pnl_metrics['filtered_avg_loss']:.2f}",
        f"  Sharpe Ratio:     {pnl_metrics['filtered_sharpe']:.4f}",
        f"\nIMPROVEMENT:",
        f"  Losses Avoided:   {pnl_metrics['losses_avoided']:,} ({pnl_metrics['loss_reduction_pct']:.1f}%)",
        f"  Wins Retained:    {pnl_metrics['wins_kept']:,} ({pnl_metrics['win_retention_pct']:.1f}%)",
        f"  PnL Improvement:  ${pnl_metrics['pnl_improvement']:,.2f} ({pnl_metrics['pnl_improvement_pct']:.1f}%)",
        f"  Sharpe Improv:    {pnl_metrics['sharpe_improvement']:.4f}",
        f"\n{'=' * 80}",
    ]

    # Save text report
    report_path = os.path.join(out_dir, f"comprehensive_metrics_{tag}.txt")
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    print(f"[SAVED] {report_path}")

    # Save confusion matrix plot
    cm_path = os.path.join(out_dir, f"confusion_matrix_{tag}.png")
    plot_confusion_matrix(y_test.values, pred_opt, ['Win', 'Loss'],
                         f"Confusion Matrix - {tag}", cm_path)

    # Save ROC curve
    roc_path = os.path.join(out_dir, f"roc_curve_{tag}.png")
    plot_roc_curve(y_test.values, proba, f"ROC Curve - {tag}", roc_path)

    # Save PnL comparison plot
    pnl_path = os.path.join(out_dir, f"pnl_comparison_{tag}.png")
    plot_pnl_comparison(pnl_metrics, f"PnL Analysis - {tag}", pnl_path)

    # Create labeled DataFrame
    labeled_df = df_test.copy()
    labeled_df['ml_loss_proba'] = proba
    labeled_df['ml_pred_loss_default'] = pred_default
    labeled_df['ml_pred_loss_optimal'] = pred_opt
    labeled_df['ml_decision'] = np.where(pred_opt == 1, 'FILTER_OUT', 'KEEP')
    labeled_df['ml_threshold'] = thr
    labeled_df['ml_test_group'] = TEST_GROUPS.get(tag, {}).get('short', tag)
    labeled_df['ml_sector'] = sector
    labeled_df['ml_timestamp'] = run_timestamp

    # Save predictions CSV
    pred_path = os.path.join(out_dir, f"predictions_{tag}.csv")
    labeled_df.to_csv(pred_path, index=False)
    print(f"[SAVED] {pred_path}")

    return metrics, pnl_metrics, labeled_df
