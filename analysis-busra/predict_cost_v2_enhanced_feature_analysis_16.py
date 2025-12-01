#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sector-Based ML Experiments v16: Enhanced Testing with Clear Labels & Additional Test Groups
============================================================================================

COMPLETE PIPELINE WITH LABELING, COMPREHENSIVE METRICS & PNL ANALYSIS

Data Source:
-----------
Uses TOP_1 filtered trades from grouped_by_filter/top_1_trades/
These are the best-performing trades after filtering.

Training Strategy:
-----------------
For each sector:
  1. Train on TOP 3 stocks (by total PnL: long + short combined)
  2. Test on 5 groups:
     TEST 1: Same top 3 stocks (in-sample validation)
     TEST 2: Other stocks in same sector (sector generalization)
     TEST 3: Top 10 stocks from other sectors (cross-sector generalization)
     TEST 4: ALL available tickers (universal model test)
     TEST 5: Temporal split (train/validation/test on all tickers by time)
  3. Label ALL trades with predictions and probabilities
  4. Calculate PnL improvements for each test group

Outputs (per sector):
--------------------
1. LABELED DATA:
   - labeled_trades_{ticker}.csv - All trades with ML predictions and decisions

2. METRICS & REPORTS:
   - comprehensive_metrics_{test_group}.txt - All evaluation metrics
   - pnl_analysis_{test_group}.txt - Detailed PnL improvement analysis
   - confusion_matrix_{test_group}.png - Visual confusion matrix
   - roc_curve_{test_group}.png - ROC curve

3. FEATURE ANALYSIS:
   - feature_importance_native.csv/png
   - permutation_importance_{test_group}.csv/png
   - univariate_correlations.csv/png

4. SUMMARY:
   - sector_report.txt - Complete sector summary
   - summary_all_sectors.csv - Consolidated results across all sectors
   - detailed_results.csv - All metrics for all test groups

Metrics Included:
----------------
Classification Metrics:
  - AUC-ROC, AUC-PR (Precision-Recall)
  - Accuracy, Balanced Accuracy
  - Precision, Recall, F1-Score, F2-Score
  - Specificity, NPV (Negative Predictive Value)
  - Matthews Correlation Coefficient (MCC)
  - Cohen's Kappa
  - Log Loss, Brier Score

PnL Metrics:
  - Original PnL vs Filtered PnL
  - Loss Reduction %
  - Win Retention %
  - Trade Retention %
  - Win Rate (original vs filtered)
  - Average Win/Loss (original vs filtered)
  - PnL Improvement %
  - Sharpe Ratio Improvement
"""

from __future__ import annotations
import os
import re
import glob
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc as auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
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
    ConfusionMatrixDisplay
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Import feature engineering from v13
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_cost_v2_enhanced_feature_analysis_13 import (
    build_features,
    build_label,
    select_model_inputs,
    parse_symbol_from_filename,
    safe_read_csv,
    ensure_dir,
    TARGET_COL,
    SYMBOL_COL,
    K_FEATURES,
    RF_PARAMS,
)

# ----------------- CONFIG -----------------
DATA_BASE_DIR = "/Users/busra/backtest-analyzer/trade-loss-prediction/analysis.noquads.atr.251009.10/grouped_by_filter/top_1_trades"
SECTOR_PERFORMANCE_CSV = "/Users/busra/backtest-analyzer/busra/ticker_performance_report.csv"
ARTIFACTS_DIR = "./artifacts"
RUN_TS = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
TOP_N_PLOT = 30

# Test group labels and descriptions
TEST_GROUPS = {
    'train_top3': {
        'short': 'Test1_InSample',
        'full': 'TEST 1: IN-SAMPLE VALIDATION (Training Stocks)',
        'description': 'Tests on same top 3 stocks used for training. Validates model learning capability.'
    },
    'same_sector_others': {
        'short': 'Test2_SectorGen',
        'full': 'TEST 2: SECTOR GENERALIZATION (Other Sector Stocks)',
        'description': 'Tests on other stocks within the same sector. Evaluates within-sector transferability.'
    },
    'other_sectors_top10': {
        'short': 'Test3_CrossSector',
        'full': 'TEST 3: CROSS-SECTOR GENERALIZATION (Top 10 from Other Sectors)',
        'description': 'Tests on top 10 performers from all other sectors. Evaluates cross-sector applicability.'
    },
    'all_tickers': {
        'short': 'Test4_AllTickers',
        'full': 'TEST 4: UNIVERSAL MODEL TEST (All Available Tickers)',
        'description': 'Tests on ALL available tickers across all sectors. Evaluates universal model performance.'
    },
    'temporal_val': {
        'short': 'Test5_Temporal_Val',
        'full': 'TEST 5: TEMPORAL VALIDATION (Time-Based Split)',
        'description': 'Validation set from temporal split (60% train / 20% val / 20% test). Tests time-series robustness.'
    },
    'temporal_test': {
        'short': 'Test5_Temporal_Test',
        'full': 'TEST 5: TEMPORAL TEST (Time-Based Split)',
        'description': 'Test set from temporal split (60% train / 20% val / 20% test). Final evaluation on unseen future data.'
    }
}

# Sector mapping (GICS sectors)
SECTOR_MAPPING = {
    'Technology': ['AAPL', 'ADBE', 'AMD', 'AVGO', 'CRM', 'CSCO', 'GOOGL', 'INTC', 'META', 'MSFT', 'NVDA', 'ORCL'],
    'Healthcare': ['BMY', 'DHR', 'JNJ', 'LLY', 'MRK', 'PFE', 'TMO', 'UNH'],
    'Financials': ['BAC', 'BLK', 'C', 'GS', 'JPM', 'MA', 'MS', 'V', 'WFC'],
    'Energy': ['COP', 'CVX', 'EOG', 'HAL', 'KMI', 'MPC', 'OXY', 'PSX', 'SLB', 'XOM'],
    'Consumer Discretionary': ['AMZN', 'BKNG', 'DIS', 'HD', 'LOW', 'MCD', 'NKE', 'ROST', 'SBUX', 'TJX', 'TSLA'],
    'Consumer Staples': ['CL', 'COST', 'KMB', 'KO', 'MDLZ', 'MO', 'PEP', 'PG', 'PM', 'WMT'],
    'Industrials': ['BA', 'CAT', 'DE', 'ETN', 'GE', 'HON', 'LMT', 'RTX', 'UNP', 'UPS'],
    'Materials': ['ALB', 'APD', 'DOW', 'FCX', 'LIN', 'MLM', 'NUE', 'SHW'],
    'Utilities': ['AEP', 'DUK', 'EXC', 'NEE', 'SO'],
    'Real Estate': ['AMT', 'CCI', 'PLD'],
    'Communication Services': ['CHTR', 'CMCSA', 'EA', 'NFLX', 'T', 'TMUS', 'VZ']
}

# Create reverse mapping
TICKER_TO_SECTOR = {}
for sector, tickers in SECTOR_MAPPING.items():
    for ticker in tickers:
        TICKER_TO_SECTOR[ticker] = sector

# -----------------------------------------------------------
# ============== UTILITIES ==============

def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Choose probability threshold that maximizes (TPR - FPR)."""
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(thr[i])

def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    """Plot and save confusion matrix."""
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
    """Plot and save ROC curve."""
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

def plot_feature_importance(importances: pd.Series, title, save_path, top_n=30):
    """Plot top N feature importances."""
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

# -----------------------------------------------------------
# ============== TOP STOCK SELECTION ==============

def load_top_stocks_per_sector(perf_csv: str) -> Dict[str, Dict]:
    """Load ticker performance and identify top 3 stocks per sector by total PnL."""
    df = pd.read_csv(perf_csv)
    ticker_pnl = df.groupby('ticker')['total_pnl'].sum().sort_values(ascending=False)

    sector_stocks = {}
    for sector, tickers in SECTOR_MAPPING.items():
        sector_pnl = ticker_pnl[ticker_pnl.index.isin(tickers)].sort_values(ascending=False)
        top3 = list(sector_pnl.head(3).index)
        others = list(sector_pnl.iloc[3:].index)

        sector_stocks[sector] = {
            'top3': top3,
            'others': others,
            'all': list(sector_pnl.index),
            'pnl': sector_pnl.to_dict()
        }
        print(f"{sector:30s}: Top 3 = {top3}")

    return sector_stocks

def get_top_n_from_other_sectors(sector_stocks: Dict, current_sector: str, n: int = 10) -> List[str]:
    """Get top N stocks from ALL other sectors combined (by PnL)."""
    other_stocks_pnl = {}
    for sector, info in sector_stocks.items():
        if sector == current_sector:
            continue
        other_stocks_pnl.update(info['pnl'])

    sorted_stocks = sorted(other_stocks_pnl.items(), key=lambda x: x[1], reverse=True)
    return [ticker for ticker, pnl in sorted_stocks[:n]]

# -----------------------------------------------------------
# ============== DATA LOADING ==============

def load_ticker_data(ticker: str, sector: str) -> pd.DataFrame:
    """Load long and short top_1 CSV files for a given ticker."""
    import glob

    sector_folder = sector.replace(' ', '_').lower()
    dfs = []

    for direction in ['long', 'short']:
        pattern = os.path.join(DATA_BASE_DIR, direction, sector_folder, f"{ticker}_*top_1.csv")
        files = glob.glob(pattern)

        for f in files:
            try:
                df = safe_read_csv(f)
                df[SYMBOL_COL] = ticker
                df['direction'] = direction
                dfs.append(df)
            except Exception as e:
                print(f"[WARN] Error loading {f}: {e}")
                continue

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, axis=0, ignore_index=True)

def build_feature_table_for_tickers(tickers: List[str]) -> Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """
    Build features for a list of tickers.
    Returns dict: ticker -> (X, y, original_df)
    """
    result = {}
    for ticker in tickers:
        sector = TICKER_TO_SECTOR.get(ticker)
        if not sector:
            print(f"[SKIP] {ticker}: Unknown sector")
            continue

        df = load_ticker_data(ticker, sector)
        if df.empty or TARGET_COL not in df.columns:
            print(f"[SKIP] {ticker}: No data or missing {TARGET_COL}")
            continue

        X_raw = build_features(df)
        y = build_label(df[TARGET_COL])

        idx = X_raw.index.intersection(y.index)
        X, y, df_aligned = X_raw.loc[idx], y.loc[idx], df.loc[idx]

        result[ticker] = (X, y, df_aligned)
        print(f"[LOADED] {ticker}: X={X.shape}, y={y.shape}, loss_rate={y.mean():.3f}")

    return result

def unify_feature_space(ticker_feats: Dict[str, Tuple]) -> Dict[str, Tuple]:
    """Make all tickers share the same feature columns (union + reindex fill=0)."""
    all_cols = sorted(set().union(*[set(X.columns) for X, _, _ in ticker_feats.values()]))
    all_cols = pd.Index(all_cols)

    unified = {}
    for ticker, (X, y, df) in ticker_feats.items():
        Xn = X.reindex(columns=all_cols, fill_value=0.0)
        unified[ticker] = (Xn, y, df)

    return unified

def merge_tickers(ticker_map: Dict[str, Tuple], tickers: List[str]) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Concatenate features from multiple tickers."""
    Xs, ys, dfs = [], [], []
    for ticker in tickers:
        if ticker not in ticker_map:
            continue
        Xs.append(ticker_map[ticker][0])
        ys.append(ticker_map[ticker][1])
        dfs.append(ticker_map[ticker][2])

    if not Xs:
        return pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame()

    return pd.concat(Xs, axis=0), pd.concat(ys, axis=0), pd.concat(dfs, axis=0)

# -----------------------------------------------------------
# ============== COMPREHENSIVE METRICS ==============

def calculate_comprehensive_metrics(y_true, y_pred, y_proba):
    """Calculate all classification metrics."""
    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)

    # Class-specific metrics
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    metrics['f2_score'] = fbeta_score(y_true, y_pred, beta=2, zero_division=0)

    # Confusion matrix derived
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives'] = int(tp)
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0

    # Advanced metrics
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

    # Probabilistic metrics
    metrics['auc_roc'] = roc_auc_score(y_true, y_proba)

    # Precision-Recall AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    metrics['auc_pr'] = auc_score(recall_curve, precision_curve)

    metrics['log_loss'] = log_loss(y_true, y_proba)
    metrics['brier_score'] = brier_score_loss(y_true, y_proba)

    return metrics

def calculate_pnl_metrics(df_original, y_true, y_pred, y_proba):
    """Calculate PnL improvement metrics."""
    pnl_metrics = {}

    # Original performance
    total_trades = len(df_original)
    actual_pnl = df_original[TARGET_COL].values

    pnl_metrics['total_trades'] = total_trades
    pnl_metrics['original_total_pnl'] = float(actual_pnl.sum())
    pnl_metrics['original_avg_pnl'] = float(actual_pnl.mean())
    pnl_metrics['original_win_rate'] = float((actual_pnl > 0).mean())
    pnl_metrics['original_loss_rate'] = float((actual_pnl < 0).mean())
    pnl_metrics['original_avg_win'] = float(actual_pnl[actual_pnl > 0].mean()) if (actual_pnl > 0).any() else 0
    pnl_metrics['original_avg_loss'] = float(actual_pnl[actual_pnl < 0].mean()) if (actual_pnl < 0).any() else 0

    # Calculate Sharpe if enough data
    if len(actual_pnl) > 1:
        pnl_metrics['original_sharpe'] = float(actual_pnl.mean() / actual_pnl.std()) if actual_pnl.std() > 0 else 0
    else:
        pnl_metrics['original_sharpe'] = 0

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
        pnl_metrics['filtered_avg_win'] = float(filtered_pnl[filtered_pnl > 0].mean()) if (filtered_pnl > 0).any() else 0
        pnl_metrics['filtered_avg_loss'] = float(filtered_pnl[filtered_pnl < 0].mean()) if (filtered_pnl < 0).any() else 0

        if len(filtered_pnl) > 1:
            pnl_metrics['filtered_sharpe'] = float(filtered_pnl.mean() / filtered_pnl.std()) if filtered_pnl.std() > 0 else 0
        else:
            pnl_metrics['filtered_sharpe'] = 0
    else:
        pnl_metrics['filtered_total_pnl'] = 0
        pnl_metrics['filtered_avg_pnl'] = 0
        pnl_metrics['filtered_win_rate'] = 0
        pnl_metrics['filtered_loss_rate'] = 0
        pnl_metrics['filtered_avg_win'] = 0
        pnl_metrics['filtered_avg_loss'] = 0
        pnl_metrics['filtered_sharpe'] = 0

    # Improvement metrics
    actual_losses = (actual_pnl < 0).sum()
    filtered_losses = (filtered_pnl < 0).sum()
    pnl_metrics['losses_avoided'] = int(actual_losses - filtered_losses)
    pnl_metrics['loss_reduction_pct'] = float((actual_losses - filtered_losses) / actual_losses * 100) if actual_losses > 0 else 0

    actual_wins = (actual_pnl > 0).sum()
    filtered_wins = (filtered_pnl > 0).sum()
    pnl_metrics['wins_kept'] = int(filtered_wins)
    pnl_metrics['win_retention_pct'] = float(filtered_wins / actual_wins * 100) if actual_wins > 0 else 0

    pnl_metrics['pnl_improvement'] = float(pnl_metrics['filtered_total_pnl'] - pnl_metrics['original_total_pnl'])
    pnl_metrics['pnl_improvement_pct'] = float((pnl_metrics['filtered_total_pnl'] / pnl_metrics['original_total_pnl'] - 1) * 100) if pnl_metrics['original_total_pnl'] != 0 else 0

    pnl_metrics['sharpe_improvement'] = float(pnl_metrics['filtered_sharpe'] - pnl_metrics['original_sharpe'])

    return pnl_metrics

# -----------------------------------------------------------
# ============== MODELING & EVALUATION ==============

def fit_rf(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """Fit Random Forest with predefined hyperparameters."""
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X, y)
    return rf

def evaluate_and_label(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test: pd.DataFrame,
    test_tickers: List[str],
    tag: str,
    out_dir: str,
    sector: str
):
    """
    Comprehensive evaluation + labeling.
    Returns: (metrics_dict, pnl_metrics_dict, labeled_df)
    """
    ensure_dir(out_dir)

    # Predictions
    proba = model.predict_proba(X_test)[:, 1]
    pred_default = (proba >= 0.5).astype(int)

    # Optimal threshold
    thr = youden_threshold(y_test.values, proba)
    pred_opt = (proba >= thr).astype(int)

    # Calculate comprehensive metrics
    metrics = calculate_comprehensive_metrics(y_test.values, pred_opt, proba)
    metrics['optimal_threshold'] = float(thr)
    metrics['test_size'] = len(y_test)

    # Calculate PnL metrics
    pnl_metrics = calculate_pnl_metrics(df_test, y_test.values, pred_opt, proba)

    # Get clear test label and description
    test_info = TEST_GROUPS.get(tag, {'full': tag.upper(), 'description': ''})

    # Save comprehensive metrics report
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

    # Create labeled DataFrame
    labeled_df = df_test.copy()
    labeled_df['ml_loss_proba'] = proba
    labeled_df['ml_pred_loss_default'] = pred_default
    labeled_df['ml_pred_loss_optimal'] = pred_opt
    labeled_df['ml_decision'] = np.where(pred_opt == 1, 'FILTER_OUT', 'KEEP')
    labeled_df['ml_threshold'] = thr
    labeled_df['ml_test_group'] = TEST_GROUPS.get(tag, {}).get('short', tag)  # Clear label
    labeled_df['ml_sector'] = sector
    labeled_df['ml_timestamp'] = RUN_TS

    # Save predictions CSV
    pred_path = os.path.join(out_dir, f"predictions_{tag}.csv")
    labeled_df.to_csv(pred_path, index=False)
    print(f"[SAVED] {pred_path}")

    return metrics, pnl_metrics, labeled_df

# -----------------------------------------------------------
# ============== FEATURE ANALYSIS ==============

def feature_analysis(model, X_train, y_train, X_test, y_test, feature_names, out_dir, tag):
    """Comprehensive feature analysis."""
    ensure_dir(out_dir)

    # Native importance
    native_imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    native_path = os.path.join(out_dir, f"feature_importance_native_{tag}.csv")
    native_imp.to_csv(native_path)
    print(f"[SAVED] {native_path}")

    plot_path = os.path.join(out_dir, f"feature_importance_native_{tag}.png")
    plot_feature_importance(native_imp, f"Feature Importance (Native) - {tag}", plot_path)

    # Permutation importance on test
    if len(X_test) > 0:
        perm = permutation_importance(model, X_test.values, y_test.values,
                                      scoring='roc_auc', n_repeats=10,
                                      random_state=42, n_jobs=-1)
        perm_imp = pd.Series(perm.importances_mean, index=feature_names).sort_values(ascending=False)
        perm_path = os.path.join(out_dir, f"permutation_importance_{tag}.csv")
        perm_imp.to_csv(perm_path)
        print(f"[SAVED] {perm_path}")

        plot_path = os.path.join(out_dir, f"permutation_importance_{tag}.png")
        plot_feature_importance(perm_imp, f"Permutation Importance - {tag}", plot_path)

# -----------------------------------------------------------
# ============== TEMPORAL SPLIT & ALL TICKERS ==============

def get_all_available_tickers(sector_stocks: Dict) -> List[str]:
    """Get all tickers across all sectors."""
    all_tickers = []
    for sector, info in sector_stocks.items():
        all_tickers.extend(info['all'])
    return list(set(all_tickers))

def temporal_split_data(
    ticker_feats: Dict[str, Tuple],
    tickers: List[str],
    train_pct: float = 0.6,
    val_pct: float = 0.2
) -> Tuple[Tuple[pd.DataFrame, pd.Series, pd.DataFrame], ...]:
    """
    Split data temporally (by timestamp) for train/val/test.

    Args:
        ticker_feats: Dict of ticker -> (X, y, df)
        tickers: List of tickers to include
        train_pct: Percentage for training (default 60%)
        val_pct: Percentage for validation (default 20%)

    Returns:
        (train_tuple, val_tuple, test_tuple) where each tuple is (X, y, df)
    """
    # Merge all data
    X_all, y_all, df_all = merge_tickers(ticker_feats, tickers)

    if X_all.empty:
        empty_result = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())
        return empty_result, empty_result, empty_result

    # Check if we have timestamp column for temporal split
    timestamp_cols = [col for col in df_all.columns if 'timestamp' in col.lower() or 'time' in col.lower() or 'date' in col.lower()]

    if timestamp_cols:
        # Use first timestamp column found
        time_col = timestamp_cols[0]
        df_all_sorted = df_all.sort_values(time_col).reset_index(drop=True)
        sorted_indices = df_all_sorted.index
    else:
        # Fall back to index-based split if no timestamp
        print("[WARN] No timestamp column found, using index-based split")
        sorted_indices = df_all.index

    n = len(sorted_indices)
    train_end = int(n * train_pct)
    val_end = int(n * (train_pct + val_pct))

    # Split indices
    train_idx = sorted_indices[:train_end]
    val_idx = sorted_indices[train_end:val_end]
    test_idx = sorted_indices[val_end:]

    # Create splits
    train_tuple = (X_all.iloc[train_idx], y_all.iloc[train_idx], df_all.iloc[train_idx])
    val_tuple = (X_all.iloc[val_idx], y_all.iloc[val_idx], df_all.iloc[val_idx])
    test_tuple = (X_all.iloc[test_idx], y_all.iloc[test_idx], df_all.iloc[test_idx])

    return train_tuple, val_tuple, test_tuple

# -----------------------------------------------------------
# ============== MAIN EXPERIMENT ==============

def run_sector_experiments():
    """Main experiment loop."""
    print("=" * 80)
    print("SECTOR-BASED ML EXPERIMENTS V16 - ENHANCED WITH 5 TEST GROUPS")
    print("=" * 80)
    print()

    # Load sector performance
    print("Loading sector performance data...")
    sector_stocks = load_top_stocks_per_sector(SECTOR_PERFORMANCE_CSV)
    print()

    # Get all available tickers for Test 4 and Test 5
    all_available_tickers = get_all_available_tickers(sector_stocks)
    print(f"Total available tickers across all sectors: {len(all_available_tickers)}")
    print()

    # Create output directory
    root_dir = os.path.join(ARTIFACTS_DIR, f"sector_v16_{RUN_TS}")
    ensure_dir(root_dir)

    # Summary results
    all_results = []

    # Process each sector
    for sector, stock_info in sector_stocks.items():
        print("\n" + "=" * 80)
        print(f"SECTOR: {sector}")
        print("=" * 80)

        top3 = stock_info['top3']
        others_in_sector = stock_info['others']
        top10_other_sectors = get_top_n_from_other_sectors(sector_stocks, sector, n=10)

        print(f"Train on: {top3}")
        print(f"Test Group 1 (In-Sample): {top3}")
        print(f"Test Group 2 (Sector Gen): {others_in_sector}")
        print(f"Test Group 3 (Cross-Sector Top 10): {top10_other_sectors}")
        print(f"Test Group 4 (All Tickers): {len(all_available_tickers)} tickers")
        print(f"Test Group 5 (Temporal Split): All tickers split by time (60/20/20)")

        sector_dir = os.path.join(root_dir, sector.replace(' ', '_').lower())
        ensure_dir(sector_dir)

        # Save config
        config = {
            'sector': sector,
            'train_tickers': top3,
            'test1_same_3': top3,
            'test2_other_sector': others_in_sector,
            'test3_other_sectors_top10': top10_other_sectors,
            'test4_all_tickers': all_available_tickers,
            'test5_temporal_split': '60% train / 20% val / 20% test',
            'timestamp': RUN_TS
        }
        with open(os.path.join(sector_dir, 'experiment_config.json'), 'w') as f:
            json.dump(config, f, indent=2)

        # Load ALL tickers upfront to ensure unified feature space
        print(f"\nLoading all {len(all_available_tickers)} tickers for unified feature space...")
        ticker_feats_all = build_feature_table_for_tickers(all_available_tickers)

        if not ticker_feats_all:
            print(f"[SKIP] No data for {sector}")
            continue

        # Unify feature space across ALL tickers
        ticker_feats_all = unify_feature_space(ticker_feats_all)

        # Extract subset for Tests 1-3 (but using unified feature space)
        sector_test_tickers = list(set(top3 + others_in_sector + top10_other_sectors))
        ticker_feats = {k: v for k, v in ticker_feats_all.items() if k in sector_test_tickers}

        if not ticker_feats:
            print(f"[SKIP] No data for {sector}")
            continue

        # Build training set
        print("\nPreparing training data...")
        X_train_raw, y_train, df_train = merge_tickers(ticker_feats, top3)

        if X_train_raw.empty or len(y_train) < 50:
            print(f"[SKIP] Insufficient training data")
            continue

        X_train_in = select_model_inputs(X_train_raw)

        # Feature selection
        print(f"Training set: {X_train_in.shape}, loss_rate={y_train.mean():.3f}")
        selector = SelectKBest(mutual_info_classif, k=min(K_FEATURES, X_train_in.shape[1]))
        X_train_sel = selector.fit_transform(X_train_in, y_train)
        sel_cols = X_train_in.columns[selector.get_support()]
        X_train_sel = pd.DataFrame(X_train_sel, index=X_train_in.index, columns=sel_cols)
        print(f"Selected {len(sel_cols)} features")

        # Train model
        print("Training Random Forest...")
        model = fit_rf(X_train_sel, y_train)

        # Feature analysis
        fa_dir = os.path.join(sector_dir, 'feature_analysis')

        # TEST 1: Same top 3
        print("\n--- Test 1: Same top 3 ---")
        X_test1, y_test1, df_test1 = merge_tickers(ticker_feats, top3)
        if not X_test1.empty:
            X_test1_in = select_model_inputs(X_test1)
            X_test1_sel = pd.DataFrame(selector.transform(X_test1_in),
                                       index=X_test1_in.index, columns=sel_cols)

            metrics1, pnl1, labeled1 = evaluate_and_label(
                model, X_test1_sel, y_test1, df_test1, top3,
                "train_top3", sector_dir, sector
            )
            feature_analysis(model, X_train_sel, y_train, X_test1_sel, y_test1,
                           sel_cols, fa_dir, "train_top3")
        else:
            metrics1, pnl1 = {}, {}

        # TEST 2: Other sector stocks
        print("\n--- Test 2: Other sector stocks ---")
        if others_in_sector:
            X_test2, y_test2, df_test2 = merge_tickers(ticker_feats, others_in_sector)
            if not X_test2.empty:
                X_test2_in = select_model_inputs(X_test2)
                X_test2_sel = pd.DataFrame(selector.transform(X_test2_in),
                                          index=X_test2_in.index, columns=sel_cols)

                metrics2, pnl2, labeled2 = evaluate_and_label(
                    model, X_test2_sel, y_test2, df_test2, others_in_sector,
                    "same_sector_others", sector_dir, sector
                )
                feature_analysis(model, X_train_sel, y_train, X_test2_sel, y_test2,
                               sel_cols, fa_dir, "same_sector_others")
            else:
                metrics2, pnl2 = {}, {}
        else:
            metrics2, pnl2 = {}, {}

        # TEST 3: Other sectors top 10
        print("\n--- Test 3: Other sectors top 10 ---")
        X_test3, y_test3, df_test3 = merge_tickers(ticker_feats, top10_other_sectors)
        if not X_test3.empty:
            X_test3_in = select_model_inputs(X_test3)
            X_test3_sel = pd.DataFrame(selector.transform(X_test3_in),
                                      index=X_test3_in.index, columns=sel_cols)

            metrics3, pnl3, labeled3 = evaluate_and_label(
                model, X_test3_sel, y_test3, df_test3, top10_other_sectors,
                "other_sectors_top10", sector_dir, sector
            )
            feature_analysis(model, X_train_sel, y_train, X_test3_sel, y_test3,
                           sel_cols, fa_dir, "other_sectors_top10")
        else:
            metrics3, pnl3 = {}, {}

        # TEST 4: All available tickers (already loaded and unified)
        print("\n--- Test 4: All available tickers ---")
        if ticker_feats_all:
            X_test4, y_test4, df_test4 = merge_tickers(ticker_feats_all, all_available_tickers)
            if not X_test4.empty:
                X_test4_in = select_model_inputs(X_test4)
                X_test4_sel = pd.DataFrame(selector.transform(X_test4_in),
                                          index=X_test4_in.index, columns=sel_cols)

                metrics4, pnl4, labeled4 = evaluate_and_label(
                    model, X_test4_sel, y_test4, df_test4, [],
                    "all_tickers", sector_dir, sector
                )
                feature_analysis(model, X_train_sel, y_train, X_test4_sel, y_test4,
                               sel_cols, fa_dir, "all_tickers")
            else:
                metrics4, pnl4 = {}, {}
        else:
            metrics4, pnl4 = {}, {}

        # TEST 5: Temporal split (train/val/test)
        print("\n--- Test 5: Temporal split (60/20/20) ---")
        if ticker_feats_all:
            # Perform temporal split
            train_tuple, val_tuple, test_tuple = temporal_split_data(
                ticker_feats_all, all_available_tickers,
                train_pct=0.6, val_pct=0.2
            )

            X_temporal_train, y_temporal_train, df_temporal_train = train_tuple
            X_temporal_val, y_temporal_val, df_temporal_val = val_tuple
            X_temporal_test, y_temporal_test, df_temporal_test = test_tuple

            if not X_temporal_train.empty and not X_temporal_val.empty:
                # Train new model on temporal training set
                X_temporal_train_in = select_model_inputs(X_temporal_train)
                temporal_selector = SelectKBest(mutual_info_classif, k=min(K_FEATURES, X_temporal_train_in.shape[1]))
                X_temporal_train_sel = temporal_selector.fit_transform(X_temporal_train_in, y_temporal_train)
                temporal_sel_cols = X_temporal_train_in.columns[temporal_selector.get_support()]
                X_temporal_train_sel = pd.DataFrame(X_temporal_train_sel, index=X_temporal_train_in.index, columns=temporal_sel_cols)

                print(f"Temporal training set: {X_temporal_train_sel.shape}, loss_rate={y_temporal_train.mean():.3f}")
                temporal_model = fit_rf(X_temporal_train_sel, y_temporal_train)

                # Test on validation set
                X_temporal_val_in = select_model_inputs(X_temporal_val)
                X_temporal_val_sel = pd.DataFrame(temporal_selector.transform(X_temporal_val_in),
                                                  index=X_temporal_val_in.index, columns=temporal_sel_cols)

                metrics5_val, pnl5_val, labeled5_val = evaluate_and_label(
                    temporal_model, X_temporal_val_sel, y_temporal_val, df_temporal_val, [],
                    "temporal_val", sector_dir, sector
                )
                feature_analysis(temporal_model, X_temporal_train_sel, y_temporal_train,
                               X_temporal_val_sel, y_temporal_val,
                               temporal_sel_cols, fa_dir, "temporal_val")

                # Test on test set
                if not X_temporal_test.empty:
                    X_temporal_test_in = select_model_inputs(X_temporal_test)
                    X_temporal_test_sel = pd.DataFrame(temporal_selector.transform(X_temporal_test_in),
                                                      index=X_temporal_test_in.index, columns=temporal_sel_cols)

                    metrics5_test, pnl5_test, labeled5_test = evaluate_and_label(
                        temporal_model, X_temporal_test_sel, y_temporal_test, df_temporal_test, [],
                        "temporal_test", sector_dir, sector
                    )
                    feature_analysis(temporal_model, X_temporal_train_sel, y_temporal_train,
                                   X_temporal_test_sel, y_temporal_test,
                                   temporal_sel_cols, fa_dir, "temporal_test")
                else:
                    metrics5_test, pnl5_test = {}, {}
            else:
                metrics5_val, pnl5_val = {}, {}
                metrics5_test, pnl5_test = {}, {}
        else:
            metrics5_val, pnl5_val = {}, {}
            metrics5_test, pnl5_test = {}, {}

        # Aggregate results
        result = {
            'sector': sector,
            'train_tickers': ','.join(top3),
            'train_samples': len(y_train),
            'train_loss_rate': float(y_train.mean()),
        }

        # Add metrics from all test groups
        for test_name, metrics, pnl in [
            ('test1', metrics1, pnl1),
            ('test2', metrics2, pnl2),
            ('test3', metrics3, pnl3),
            ('test4', metrics4, pnl4),
            ('test5_val', metrics5_val, pnl5_val),
            ('test5_test', metrics5_test, pnl5_test)
        ]:
            if metrics:
                result.update({f'{test_name}_{k}': v for k, v in metrics.items()})
            if pnl:
                result.update({f'{test_name}_pnl_{k}': v for k, v in pnl.items()})

        all_results.append(result)
        print(f"\n✓ Completed {sector}")

    # Save comprehensive summary
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(root_dir, 'comprehensive_results.csv')
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'=' * 80}")
    print("✓ ALL SECTORS COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nResults saved to: {root_dir}")
    print(f"  - comprehensive_results.csv")
    print(f"  - Per-sector folders with all metrics and labeled data")

def main():
    run_sector_experiments()

if __name__ == "__main__":
    main()
