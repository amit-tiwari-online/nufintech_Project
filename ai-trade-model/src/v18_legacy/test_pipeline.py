#!/usr/bin/env python3
"""
Simple Test Script for V18 Modular Pipeline
============================================

This script tests the modular pipeline on a single ticker.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v18_modular.config import TARGET_COL
from v18_modular.data import load_ticker_data
from v18_modular.features import (
    build_features,
    build_label,
    select_model_inputs
)
from v18_modular.models import fit_rf, youden_threshold
from v18_modular.metrics import (
    calculate_comprehensive_metrics,
    calculate_pnl_metrics
)
from v18_modular.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance
)
from v18_modular.utils import ensure_dir

from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split

import pandas as pd


def test_single_ticker(ticker: str = 'AAPL', sector: str = 'Technology'):
    """
    Test pipeline on a single ticker.

    Args:
        ticker: Ticker symbol
        sector: Sector name
    """
    print("="*80)
    print(f"TESTING V18 MODULAR PIPELINE ON {ticker}")
    print("="*80)

    # ============================================================
    # STEP 1: LOAD DATA
    # ============================================================
    print(f"\n[1/8] Loading data for {ticker}...")
    df = load_ticker_data(ticker, sector)

    if df.empty or TARGET_COL not in df.columns:
        print(f"[ERROR] No data found for {ticker}")
        return

    print(f"   Loaded {len(df)} trades")

    # ============================================================
    # STEP 2: BUILD FEATURES
    # ============================================================
    print("\n[2/8] Building features...")
    X_raw = build_features(df)
    y = build_label(df[TARGET_COL])

    # Align indices
    idx = X_raw.index.intersection(y.index)
    X, y, df_aligned = X_raw.loc[idx], y.loc[idx], df.loc[idx]

    print(f"   Feature matrix: {X.shape}")
    print(f"   Loss rate: {y.mean():.3f}")

    # ============================================================
    # STEP 3: SELECT MODEL INPUTS
    # ============================================================
    print("\n[3/8] Selecting model inputs (exclude desc_* and signal)...")
    X_model = select_model_inputs(X)
    print(f"   Model features: {X_model.shape[1]} columns")

    # ============================================================
    # STEP 4: TRAIN/TEST SPLIT
    # ============================================================
    print("\n[4/8] Splitting data (70/30)...")
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X_model, y, df_aligned,
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")

    # ============================================================
    # STEP 5: FEATURE SELECTION
    # ============================================================
    print("\n[5/8] Feature selection (SelectKBest, k=120)...")
    selector = SelectKBest(mutual_info_classif, k=min(120, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)

    selected_features = X_train.columns[selector.get_support()]
    print(f"   Selected {len(selected_features)} features")

    # ============================================================
    # STEP 6: TRAIN MODEL
    # ============================================================
    print("\n[6/8] Training Random Forest...")
    X_train_df = pd.DataFrame(X_train_selected, columns=selected_features, index=X_train.index)
    model = fit_rf(X_train_df, y_train)

    # Get feature importances
    importances = pd.Series(
        model.feature_importances_,
        index=selected_features
    ).sort_values(ascending=False)

    print(f"   Model trained with {model.n_estimators} trees")
    print(f"   Top 5 features:")
    for feat, imp in importances.head(5).items():
        print(f"      {feat}: {imp:.4f}")

    # ============================================================
    # STEP 7: EVALUATE
    # ============================================================
    print("\n[7/8] Evaluating...")
    X_test_df = pd.DataFrame(X_test_selected, columns=selected_features, index=X_test.index)

    y_proba = model.predict_proba(X_test_df)[:, 1]

    # Find optimal threshold
    threshold = youden_threshold(y_test.values, y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    print(f"   Optimal threshold (Youden): {threshold:.4f}")

    # Calculate metrics
    clf_metrics = calculate_comprehensive_metrics(y_test.values, y_pred, y_proba)
    pnl_metrics = calculate_pnl_metrics(df_test, y_test.values, y_pred, y_proba)

    print(f"\n   Classification Metrics:")
    print(f"      AUC-ROC: {clf_metrics['auc_roc']:.4f}")
    print(f"      F1-Score: {clf_metrics['f1_score']:.4f}")
    print(f"      Precision: {clf_metrics['precision']:.4f}")
    print(f"      Recall: {clf_metrics['recall']:.4f}")

    print(f"\n   PnL Metrics:")
    print(f"      Original PnL: ${pnl_metrics['original_total_pnl']:.2f}")
    print(f"      Filtered PnL: ${pnl_metrics['filtered_total_pnl']:.2f}")
    print(f"      Loss Reduction: {pnl_metrics['loss_reduction_pct']:.1f}%")
    print(f"      Win Retention: {pnl_metrics['win_retention_pct']:.1f}%")
    print(f"      Trades Kept: {pnl_metrics['trades_kept_pct']:.1f}%")

    # ============================================================
    # STEP 8: SAVE VISUALIZATIONS
    # ============================================================
    print("\n[8/8] Saving visualizations...")
    out_dir = f"./test_output/{ticker}"
    ensure_dir(out_dir)

    # Confusion matrix
    plot_confusion_matrix(
        y_test, y_pred,
        labels=['Win', 'Loss'],
        title=f'{ticker} - Confusion Matrix',
        save_path=os.path.join(out_dir, 'confusion_matrix.png')
    )

    # ROC curve
    plot_roc_curve(
        y_test, y_proba,
        title=f'{ticker} - ROC Curve',
        save_path=os.path.join(out_dir, 'roc_curve.png')
    )

    # Feature importance
    plot_feature_importance(
        importances,
        title=f'{ticker} - Feature Importance',
        save_path=os.path.join(out_dir, 'feature_importance.png'),
        top_n=30
    )

    print(f"\n   Plots saved to: {out_dir}/")

    print("\n" + "="*80)
    print("TEST COMPLETED SUCCESSFULLY")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Test with AAPL
    test_single_ticker('AAPL', 'Technology')
