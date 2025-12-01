#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sector-Based ML Experiments v17: Enhanced with Per-Ticker Temporal Split & Descriptive Headers
================================================================================================

COMPLETE PIPELINE WITH LABELING, COMPREHENSIVE METRICS & PNL ANALYSIS

NEW IN V17:
-----------
1. Renamed CSV summary headers to be more descriptive (based on train data)
2. Added TEST 6: Per-ticker temporal split (60-20-20 split for EACH ticker, then merge)

Data Source:
-----------
Uses TOP_1 filtered trades from grouped_by_filter/top_1_trades/
These are the best-performing trades after filtering.

Training Strategy:
-----------------
For each sector:
  1. Train on TOP 3 stocks (by total PnL: long + short combined)
  2. Test on 6 groups:
     TEST 1: Same top 3 stocks (in-sample validation)
     TEST 2: Other stocks in same sector (sector generalization)
     TEST 3: Top 10 stocks from other sectors (cross-sector generalization)
     TEST 4: ALL available tickers (universal model test)
     TEST 5: Global temporal split (all tickers merged, then split by time 60-20-20)
     TEST 6: Per-ticker temporal split (each ticker split 60-20-20, then merged)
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

import json
import os
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc as auc_score,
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

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import feature engineering from v13
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_cost_v2_enhanced_feature_analysis_13 import (
    build_features,
    build_label,
    select_model_inputs,
    safe_read_csv,
    ensure_dir,
    TARGET_COL,
    SYMBOL_COL,
    K_FEATURES,
    RF_PARAMS,
)

# ----------------- CONFIG -----------------
DATA_BASE_DIR = ("/Users/busra/backtest-analyzer/busra/data/analysis.noquads.atr.251009.10/grouped_by_filter"
                 "/top_1_trades")
SECTOR_PERFORMANCE_CSV = "/Users/busra/backtest-analyzer/busra/ticker_performance_report.csv"
ARTIFACTS_DIR = "./artifacts"
RUN_TS = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
TOP_N_PLOT = 30

# Test group labels and descriptions
TEST_GROUPS = {
    'train_top3': {
        'short': 'InSample_Top3',
        'csv_prefix': 'train_top3',
        'full': 'TEST 1: IN-SAMPLE VALIDATION (Training Stocks)',
        'description': 'Tests on same top 3 stocks used for training. Validates model learning capability.'
    },
    'same_sector_others': {
        'short': 'SectorGen_OtherStocks',
        'csv_prefix': 'sector_others',
        'full': 'TEST 2: SECTOR GENERALIZATION (Other Sector Stocks)',
        'description': 'Tests on other stocks within the same sector. Evaluates within-sector transferability.'
    },
    'other_sectors_top10': {
        'short': 'CrossSector_Top10',
        'csv_prefix': 'cross_sector',
        'full': 'TEST 3: CROSS-SECTOR GENERALIZATION (Top 10 from Other Sectors)',
        'description': 'Tests on top 10 performers from all other sectors. Evaluates cross-sector applicability.'
    },
    'all_tickers': {
        'short': 'Universal_AllTickers',
        'csv_prefix': 'all_tickers',
        'full': 'TEST 4: UNIVERSAL MODEL TEST (All Available Tickers)',
        'description': 'Tests on ALL available tickers across all sectors. Evaluates universal model performance.'
    },
    'temporal_val': {
        'short': 'GlobalTemporal_Val',
        'csv_prefix': 'global_temporal_val',
        'full': 'TEST 5: GLOBAL TEMPORAL VALIDATION (Time-Based Split)',
        'description': 'Validation set from global temporal split (all tickers merged, then 60% train / 20% val / 20% test). Tests time-series robustness.'
    },
    'temporal_test': {
        'short': 'GlobalTemporal_Test',
        'csv_prefix': 'global_temporal_test',
        'full': 'TEST 5: GLOBAL TEMPORAL TEST (Time-Based Split)',
        'description': 'Test set from global temporal split (all tickers merged, then 60% train / 20% val / 20% test). Final evaluation on unseen future data.'
    },
    'per_ticker_temporal_val': {
        'short': 'PerTickerTemporal_Val',
        'csv_prefix': 'per_ticker_temporal_val',
        'full': 'TEST 6: PER-TICKER TEMPORAL VALIDATION (Per-Ticker Time Split)',
        'description': 'Validation set from per-ticker temporal split (each ticker split 60-20-20, then merged). Ensures temporal integrity per ticker.'
    },
    'per_ticker_temporal_test': {
        'short': 'PerTickerTemporal_Test',
        'csv_prefix': 'per_ticker_temporal_test',
        'full': 'TEST 6: PER-TICKER TEMPORAL TEST (Per-Ticker Time Split)',
        'description': 'Test set from per-ticker temporal split (each ticker split 60-20-20, then merged). Final evaluation with per-ticker temporal integrity.'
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
        pnl_metrics['filtered_avg_win'] = float(filtered_pnl[filtered_pnl > 0].mean()) if (
                filtered_pnl > 0).any() else 0
        pnl_metrics['filtered_avg_loss'] = float(filtered_pnl[filtered_pnl < 0].mean()) if (
                filtered_pnl < 0).any() else 0

        if len(filtered_pnl) > 1:
            pnl_metrics['filtered_sharpe'] = float(
                filtered_pnl.mean() / filtered_pnl.std()) if filtered_pnl.std() > 0 else 0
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
    pnl_metrics['loss_reduction_pct'] = float(
        (actual_losses - filtered_losses) / actual_losses * 100) if actual_losses > 0 else 0

    actual_wins = (actual_pnl > 0).sum()
    filtered_wins = (filtered_pnl > 0).sum()
    pnl_metrics['wins_kept'] = int(filtered_wins)
    pnl_metrics['win_retention_pct'] = float(filtered_wins / actual_wins * 100) if actual_wins > 0 else 0

    pnl_metrics['pnl_improvement'] = float(pnl_metrics['filtered_total_pnl'] - pnl_metrics['original_total_pnl'])
    pnl_metrics['pnl_improvement_pct'] = float(
        (pnl_metrics['filtered_total_pnl'] / pnl_metrics['original_total_pnl'] - 1) * 100) if pnl_metrics[
                                                                                                  'original_total_pnl'] != 0 else 0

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
    Split data temporally (by timestamp) for train/val/test - GLOBAL APPROACH.
    Merges all tickers first, then splits by time.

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
    timestamp_cols = [col for col in df_all.columns if
                      'timestamp' in col.lower() or 'time' in col.lower() or 'date' in col.lower()]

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


def per_ticker_temporal_split_data(
        ticker_feats: Dict[str, Tuple],
        tickers: List[str],
        train_pct: float = 0.6,
        val_pct: float = 0.2
) -> Tuple[Tuple[pd.DataFrame, pd.Series, pd.DataFrame], ...]:
    """
    Split data temporally PER TICKER, then merge - NEW APPROACH.
    Each ticker is split 60-20-20 by time, then all train portions are merged,
    all val portions are merged, and all test portions are merged.

    Args:
        ticker_feats: Dict of ticker -> (X, y, df)
        tickers: List of tickers to include
        train_pct: Percentage for training (default 60%)
        val_pct: Percentage for validation (default 20%)

    Returns:
        (train_tuple, val_tuple, test_tuple) where each tuple is (X, y, df)
    """
    train_Xs, train_ys, train_dfs = [], [], []
    val_Xs, val_ys, val_dfs = [], [], []
    test_Xs, test_ys, test_dfs = [], [], []

    for ticker in tickers:
        if ticker not in ticker_feats:
            continue

        X_ticker, y_ticker, df_ticker = ticker_feats[ticker]

        if X_ticker.empty:
            continue

        # Find timestamp column
        timestamp_cols = [col for col in df_ticker.columns if
                          'timestamp' in col.lower() or 'time' in col.lower() or 'date' in col.lower()]

        if timestamp_cols:
            # Sort by timestamp
            time_col = timestamp_cols[0]
            sorted_df = df_ticker.sort_values(time_col).reset_index(drop=True)
            sorted_indices = sorted_df.index.tolist()
        else:
            # Use existing order
            sorted_indices = list(range(len(df_ticker)))

        n = len(sorted_indices)
        if n == 0:
            continue

        # Calculate split points
        train_end = int(n * train_pct)
        val_end = int(n * (train_pct + val_pct))

        # Get indices for each split
        train_idx = sorted_indices[:train_end]
        val_idx = sorted_indices[train_end:val_end]
        test_idx = sorted_indices[val_end:]

        # Append to respective lists
        if len(train_idx) > 0:
            train_Xs.append(X_ticker.iloc[train_idx])
            train_ys.append(y_ticker.iloc[train_idx])
            train_dfs.append(df_ticker.iloc[train_idx])

        if len(val_idx) > 0:
            val_Xs.append(X_ticker.iloc[val_idx])
            val_ys.append(y_ticker.iloc[val_idx])
            val_dfs.append(df_ticker.iloc[val_idx])

        if len(test_idx) > 0:
            test_Xs.append(X_ticker.iloc[test_idx])
            test_ys.append(y_ticker.iloc[test_idx])
            test_dfs.append(df_ticker.iloc[test_idx])

    # Merge all splits
    if train_Xs:
        train_tuple = (pd.concat(train_Xs, axis=0), pd.concat(train_ys, axis=0), pd.concat(train_dfs, axis=0))
    else:
        train_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    if val_Xs:
        val_tuple = (pd.concat(val_Xs, axis=0), pd.concat(val_ys, axis=0), pd.concat(val_dfs, axis=0))
    else:
        val_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    if test_Xs:
        test_tuple = (pd.concat(test_Xs, axis=0), pd.concat(test_ys, axis=0), pd.concat(test_dfs, axis=0))
    else:
        test_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    return train_tuple, val_tuple, test_tuple


# -----------------------------------------------------------
# ============== MAIN EXPERIMENT ==============

def run_sector_experiments():
    """Main experiment loop."""
    print("=" * 80)
    print("SECTOR-BASED ML EXPERIMENTS V17 - WITH PER-TICKER TEMPORAL SPLIT")
    print("=" * 80)
    print()

    # Load sector performance
    print("Loading sector performance data...")
    sector_stocks = load_top_stocks_per_sector(SECTOR_PERFORMANCE_CSV)
    print()

    # Get all available tickers for Test 4, 5, and 6
    all_available_tickers = get_all_available_tickers(sector_stocks)
    print(f"Total available tickers across all sectors: {len(all_available_tickers)}")
    print()

    # Create output directory
    root_dir = os.path.join(ARTIFACTS_DIR, f"sector_v17_{RUN_TS}")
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
        print(f"Test Group 5 (Global Temporal Split): All tickers merged, then split 60/20/20")
        print(f"Test Group 6 (Per-Ticker Temporal Split): Each ticker split 60/20/20, then merged")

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
            'test5_global_temporal_split': '60% train / 20% val / 20% test (all tickers merged first)',
            'test6_per_ticker_temporal_split': '60% train / 20% val / 20% test (each ticker split, then merged)',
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

        # Initialize results storage
        metrics_results = {}
        pnl_results = {}

        # TEST 1: Same top 3
        print("\n--- Test 1: In-Sample (Same top 3) ---")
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
            metrics_results['train_top3'] = metrics1
            pnl_results['train_top3'] = pnl1
        else:
            metrics_results['train_top3'] = {}
            pnl_results['train_top3'] = {}

        # TEST 2: Other sector stocks
        print("\n--- Test 2: Sector Generalization (Other sector stocks) ---")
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
                metrics_results['same_sector_others'] = metrics2
                pnl_results['same_sector_others'] = pnl2
            else:
                metrics_results['same_sector_others'] = {}
                pnl_results['same_sector_others'] = {}
        else:
            metrics_results['same_sector_others'] = {}
            pnl_results['same_sector_others'] = {}

        # TEST 3: Other sectors top 10
        print("\n--- Test 3: Cross-Sector (Top 10 from other sectors) ---")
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
            metrics_results['other_sectors_top10'] = metrics3
            pnl_results['other_sectors_top10'] = pnl3
        else:
            metrics_results['other_sectors_top10'] = {}
            pnl_results['other_sectors_top10'] = {}

        # TEST 4: All available tickers
        print("\n--- Test 4: Universal (All available tickers) ---")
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
                metrics_results['all_tickers'] = metrics4
                pnl_results['all_tickers'] = pnl4
            else:
                metrics_results['all_tickers'] = {}
                pnl_results['all_tickers'] = {}
        else:
            metrics_results['all_tickers'] = {}
            pnl_results['all_tickers'] = {}

        # TEST 5: Global temporal split (merge first, then split)
        print("\n--- Test 5: Global Temporal Split (60/20/20 on merged data) ---")
        if ticker_feats_all:
            # Perform global temporal split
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
                X_temporal_train_sel = pd.DataFrame(X_temporal_train_sel, index=X_temporal_train_in.index,
                                                    columns=temporal_sel_cols)

                print(
                    f"Global temporal training set: {X_temporal_train_sel.shape}, loss_rate={y_temporal_train.mean():.3f}")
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
                metrics_results['temporal_val'] = metrics5_val
                pnl_results['temporal_val'] = pnl5_val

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
                    metrics_results['temporal_test'] = metrics5_test
                    pnl_results['temporal_test'] = pnl5_test
                else:
                    metrics_results['temporal_test'] = {}
                    pnl_results['temporal_test'] = {}
            else:
                metrics_results['temporal_val'] = {}
                pnl_results['temporal_val'] = {}
                metrics_results['temporal_test'] = {}
                pnl_results['temporal_test'] = {}
        else:
            metrics_results['temporal_val'] = {}
            pnl_results['temporal_val'] = {}
            metrics_results['temporal_test'] = {}
            pnl_results['temporal_test'] = {}

        # TEST 6: Per-ticker temporal split (split each ticker, then merge)
        print("\n--- Test 6: Per-Ticker Temporal Split (60/20/20 per ticker, then merged) ---")
        if ticker_feats_all:
            # Perform per-ticker temporal split
            train_tuple_pt, val_tuple_pt, test_tuple_pt = per_ticker_temporal_split_data(
                ticker_feats_all, all_available_tickers,
                train_pct=0.6, val_pct=0.2
            )

            X_pt_train, y_pt_train, df_pt_train = train_tuple_pt
            X_pt_val, y_pt_val, df_pt_val = val_tuple_pt
            X_pt_test, y_pt_test, df_pt_test = test_tuple_pt

            if not X_pt_train.empty and not X_pt_val.empty:
                # Train new model on per-ticker temporal training set
                X_pt_train_in = select_model_inputs(X_pt_train)
                pt_selector = SelectKBest(mutual_info_classif, k=min(K_FEATURES, X_pt_train_in.shape[1]))
                X_pt_train_sel = pt_selector.fit_transform(X_pt_train_in, y_pt_train)
                pt_sel_cols = X_pt_train_in.columns[pt_selector.get_support()]
                X_pt_train_sel = pd.DataFrame(X_pt_train_sel, index=X_pt_train_in.index, columns=pt_sel_cols)

                print(f"Per-ticker temporal training set: {X_pt_train_sel.shape}, loss_rate={y_pt_train.mean():.3f}")
                pt_model = fit_rf(X_pt_train_sel, y_pt_train)

                # Test on validation set
                X_pt_val_in = select_model_inputs(X_pt_val)
                X_pt_val_sel = pd.DataFrame(pt_selector.transform(X_pt_val_in),
                                            index=X_pt_val_in.index, columns=pt_sel_cols)

                metrics6_val, pnl6_val, labeled6_val = evaluate_and_label(
                    pt_model, X_pt_val_sel, y_pt_val, df_pt_val, [],
                    "per_ticker_temporal_val", sector_dir, sector
                )
                feature_analysis(pt_model, X_pt_train_sel, y_pt_train,
                                 X_pt_val_sel, y_pt_val,
                                 pt_sel_cols, fa_dir, "per_ticker_temporal_val")
                metrics_results['per_ticker_temporal_val'] = metrics6_val
                pnl_results['per_ticker_temporal_val'] = pnl6_val

                # Test on test set
                if not X_pt_test.empty:
                    X_pt_test_in = select_model_inputs(X_pt_test)
                    X_pt_test_sel = pd.DataFrame(pt_selector.transform(X_pt_test_in),
                                                 index=X_pt_test_in.index, columns=pt_sel_cols)

                    metrics6_test, pnl6_test, labeled6_test = evaluate_and_label(
                        pt_model, X_pt_test_sel, y_pt_test, df_pt_test, [],
                        "per_ticker_temporal_test", sector_dir, sector
                    )
                    feature_analysis(pt_model, X_pt_train_sel, y_pt_train,
                                     X_pt_test_sel, y_pt_test,
                                     pt_sel_cols, fa_dir, "per_ticker_temporal_test")
                    metrics_results['per_ticker_temporal_test'] = metrics6_test
                    pnl_results['per_ticker_temporal_test'] = pnl6_test
                else:
                    metrics_results['per_ticker_temporal_test'] = {}
                    pnl_results['per_ticker_temporal_test'] = {}
            else:
                metrics_results['per_ticker_temporal_val'] = {}
                pnl_results['per_ticker_temporal_val'] = {}
                metrics_results['per_ticker_temporal_test'] = {}
                pnl_results['per_ticker_temporal_test'] = {}
        else:
            metrics_results['per_ticker_temporal_val'] = {}
            pnl_results['per_ticker_temporal_val'] = {}
            metrics_results['per_ticker_temporal_test'] = {}
            pnl_results['per_ticker_temporal_test'] = {}

        # Aggregate results with DESCRIPTIVE COLUMN NAMES
        result = {
            'sector': sector,
            'train_tickers': ','.join(top3),
            'train_samples': len(y_train),
            'train_loss_rate': float(y_train.mean()),
        }

        # Add metrics from all test groups with descriptive prefixes
        for tag, metrics in metrics_results.items():
            csv_prefix = TEST_GROUPS.get(tag, {}).get('csv_prefix', tag)
            if metrics:
                result.update({f'{csv_prefix}_{k}': v for k, v in metrics.items()})

        for tag, pnl in pnl_results.items():
            csv_prefix = TEST_GROUPS.get(tag, {}).get('csv_prefix', tag)
            if pnl:
                result.update({f'{csv_prefix}_pnl_{k}': v for k, v in pnl.items()})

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
    print(f"  - comprehensive_results.csv (with descriptive column names)")
    print(f"  - Per-sector folders with all metrics and labeled data")
    print(f"\nTest Groups:")
    print(f"  1. In-Sample (train_top3_*)")
    print(f"  2. Sector Generalization (sector_others_*)")
    print(f"  3. Cross-Sector (cross_sector_*)")
    print(f"  4. Universal (all_tickers_*)")
    print(f"  5. Global Temporal (global_temporal_val_*, global_temporal_test_*)")
    print(f"  6. Per-Ticker Temporal (per_ticker_temporal_val_*, per_ticker_temporal_test_*)")


def main():
    run_sector_experiments()


if __name__ == "__main__":
    main()
