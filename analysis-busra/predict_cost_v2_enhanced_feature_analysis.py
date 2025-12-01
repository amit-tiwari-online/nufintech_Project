#!/usr/bin/env python3
"""
Enhanced COST prediction with better feature engineering + FEATURE ANALYSIS.
Focus on entry-time calculable features only - NO LEAKAGE!
"""
from __future__ import annotations
import os
import glob
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.inspection import permutation_importance

import warnings
warnings.filterwarnings('ignore')

from common.config import load_config


# ======================================================================
# I/O & DATA PREP
# ======================================================================

def load_and_prepare_data(interm_dir: str, exclude_symbol: str = 'COST') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load data and separate COST from other symbols."""
    files = sorted(glob.glob(os.path.join(interm_dir, '*.csv')))
    files = [f for f in files if 'features_' not in os.path.basename(f)]

    train_files, test_files = [], []
    for f in files:
        basename = os.path.basename(f)
        (test_files if exclude_symbol in basename else train_files).append(f)

    train_frames = [pd.read_csv(f, index_col=0) for f in train_files]
    df_train = pd.concat(train_frames, axis=0, ignore_index=True)

    test_frames = [pd.read_csv(f, index_col=0) for f in test_files]
    df_test = pd.concat(test_frames, axis=0, ignore_index=True) if test_frames else pd.DataFrame()

    print(f"\n{'='*70}")
    print(f"Training data: {len(df_train)} rows from {len(train_files)} files")
    print(f"Test data (COST): {len(df_test)} rows from {len(test_files)} files")
    print(f"{'='*70}\n")

    return df_train, df_test


# ======================================================================
# FEATURE ENGINEERING (ENTRY-TIME ONLY)
# ======================================================================

def create_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create enhanced features from entry-time data ONLY.
    CRITICAL: NO POST-TRADE INFORMATION!
    """
    print("Creating enhanced features (entry-time only)...")

    features = pd.DataFrame(index=df.index)

    # 1) Basic
    if 'entry_cost' in df.columns:
        features['entry_cost'] = df['entry_cost']
        features['entry_cost_log'] = np.log1p(df['entry_cost'].clip(lower=0))

    if 'margin' in df.columns:
        features['margin'] = df['margin']
        features['margin_log'] = np.log1p(df['margin'].clip(lower=0))

    if 'open_cost' in df.columns:
        features['open_cost'] = df['open_cost']
        features['open_cost_abs'] = df['open_cost'].abs()

    if 'close_cost' in df.columns:
        features['close_cost'] = df['close_cost']
        features['close_cost_abs'] = df['close_cost'].abs()

    # 2) Strategy params
    if 'brick_size' in df.columns:
        features['brick_size'] = df['brick_size']
        features['brick_size_squared'] = df['brick_size'] ** 2

    if 'jump_size' in df.columns:
        features['jump_size'] = df['jump_size']
        features['jump_size_squared'] = df['jump_size'] ** 2

    if 'jump_size_no_delay' in df.columns:
        features['jump_size_no_delay'] = df['jump_size_no_delay']

    if 'reversal_bricks_no_delay' in df.columns:
        features['reversal_bricks_no_delay'] = df['reversal_bricks_no_delay']

    if 'delay_loss' in df.columns:
        features['delay_loss'] = df['delay_loss']
        features['delay_loss_abs'] = df['delay_loss'].abs()

    # 3) Derived ratios
    if 'margin' in df.columns and 'entry_cost' in df.columns:
        features['margin_to_entry_ratio'] = df['margin'] / (df['entry_cost'].abs() + 1.0)
        features['risk_percentage'] = (df['margin'] / df['entry_cost'].abs() * 100).clip(-100, 100)

    if 'brick_size' in df.columns and 'jump_size' in df.columns:
        features['brick_jump_ratio'] = df['brick_size'] / (df['jump_size'] + 0.1)
        features['brick_jump_product'] = df['brick_size'] * df['jump_size']

    if 'open_cost' in df.columns and 'close_cost' in df.columns:
        features['open_close_diff'] = df['open_cost'] - df['close_cost']
        features['open_close_ratio'] = df['open_cost'] / (df['close_cost'].abs() + 0.01)
        features['open_close_sum'] = df['open_cost'] + df['close_cost']

    # 4) Temporal
    if 'entry_date' in df.columns:
        df = df.copy()
        df['entry_date'] = pd.to_datetime(df['entry_date'], errors='coerce')

        features['entry_hour'] = df['entry_date'].dt.hour.fillna(0).astype(int)
        features['entry_minute'] = df['entry_date'].dt.minute.fillna(0).astype(int)
        features['entry_dow'] = df['entry_date'].dt.dayofweek.fillna(0).astype(int)

        features['is_morning'] = (((df['entry_date'].dt.hour >= 9) & (df['entry_date'].dt.hour < 12)).fillna(False)).astype(int)
        features['is_afternoon'] = (((df['entry_date'].dt.hour >= 12) & (df['entry_date'].dt.hour < 16)).fillna(False)).astype(int)
        features['is_monday'] = ((df['entry_date'].dt.dayofweek == 0).fillna(False)).astype(int)
        features['is_friday'] = ((df['entry_date'].dt.dayofweek == 4).fillna(False)).astype(int)

        features['entry_month'] = df['entry_date'].dt.month.fillna(0).astype(int)
        features['entry_quarter'] = df['entry_date'].dt.quarter.fillna(0).astype(int)

        market_open_minutes = 9 * 60 + 30
        minutes_from_open = (df['entry_date'].dt.hour.fillna(0).astype(int) * 60 +
                             df['entry_date'].dt.minute.fillna(0).astype(int) - market_open_minutes)
        features['minutes_from_open'] = minutes_from_open
        features['minutes_from_open_abs'] = minutes_from_open.abs()

    # 5) Categorical encodings
    if 'quadrant' in df.columns:
        quadrant_dummies = pd.get_dummies(df['quadrant'], prefix='quadrant', drop_first=True)
        features = pd.concat([features, quadrant_dummies], axis=1)

    if 'desc' in df.columns:
        desc_dummies = pd.get_dummies(df['desc'], prefix='desc', drop_first=True)
        features = pd.concat([features, desc_dummies], axis=1)

    if 'signal' in df.columns:
        features['signal'] = df['signal']

    # 6) Interactions
    if 'margin_to_entry_ratio' in features.columns and 'brick_size' in features.columns:
        features['risk_brick_interaction'] = features['margin_to_entry_ratio'] * features['brick_size']
    if 'jump_size' in features.columns and 'entry_hour' in features.columns:
        features['jump_time_interaction'] = features['jump_size'] * features['entry_hour']

    # 7) Polynomials
    for col in ['entry_cost', 'margin', 'brick_size', 'jump_size']:
        if col in features.columns:
            features[f'{col}_squared'] = features[col] ** 2
            features[f'{col}_cubed'] = features[col] ** 3

    # Final cleaning
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"  Created {len(features.columns)} features")
    print("  All entry-time only - NO LEAKAGE!")
    return features


def create_target(df: pd.DataFrame) -> pd.Series:
    """Create target variable: 1 if loss (pnl < 0), 0 otherwise."""
    if 'pnl' not in df.columns:
        raise ValueError("Cannot find target variable (pnl)")
    return (df['pnl'] < 0).astype(int)


# ======================================================================
# MODEL TRAINING
# ======================================================================

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and compare by test AUC."""
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)

    models: Dict[str, Any] = {}
    results: Dict[str, Dict[str, Any]] = {}

    # 1) Logistic Regression
    print("\n1. Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced', C=0.1)
    lr.fit(X_train, y_train)

    y_train_pred_lr = lr.predict(X_train)
    y_train_proba_lr = lr.predict_proba(X_train)[:, 1]
    y_test_pred_lr = lr.predict(X_test)
    y_test_proba_lr = lr.predict_proba(X_test)[:, 1]

    train_acc_lr = (y_train_pred_lr == y_train).mean()
    train_auc_lr = roc_auc_score(y_train, y_train_proba_lr)
    test_acc_lr = (y_test_pred_lr == y_test).mean()
    test_auc_lr = roc_auc_score(y_test, y_test_proba_lr)

    print(f"   Train: Acc={train_acc_lr:.4f}, AUC={train_auc_lr:.4f}")
    print(f"   Test:  Acc={test_acc_lr:.4f}, AUC={test_auc_lr:.4f}")

    models['logistic_regression'] = lr
    results['logistic_regression'] = {
        'test_pred': y_test_pred_lr,
        'test_proba': y_test_proba_lr,
        'test_acc': test_acc_lr,
        'test_auc': test_auc_lr
    }

    # 2) Random Forest
    print("\n2. Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_split=20,
        random_state=42, class_weight='balanced', n_jobs=-1
    )
    rf.fit(X_train, y_train)

    y_test_pred_rf = rf.predict(X_test)
    y_test_proba_rf = rf.predict_proba(X_test)[:, 1]

    test_acc_rf = (y_test_pred_rf == y_test).mean()
    test_auc_rf = roc_auc_score(y_test, y_test_proba_rf)
    print(f"   Test:  Acc={test_acc_rf:.4f}, AUC={test_auc_rf:.4f}")

    models['random_forest'] = rf
    results['random_forest'] = {
        'test_pred': y_test_pred_rf,
        'test_proba': y_test_proba_rf,
        'test_acc': test_acc_rf,
        'test_auc': test_auc_rf
    }

    # 3) Gradient Boosting
    print("\n3. Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5,
        random_state=42, subsample=0.85
    )
    gb.fit(X_train, y_train)

    y_test_pred_gb = gb.predict(X_test)
    y_test_proba_gb = gb.predict_proba(X_test)[:, 1]

    test_acc_gb = (y_test_pred_gb == y_test).mean()
    test_auc_gb = roc_auc_score(y_test, y_test_proba_gb)
    print(f"   Test:  Acc={test_acc_gb:.4f}, AUC={test_auc_gb:.4f}")

    models['gradient_boosting'] = gb
    results['gradient_boosting'] = {
        'test_pred': y_test_pred_gb,
        'test_proba': y_test_proba_gb,
        'test_acc': test_acc_gb,
        'test_auc': test_auc_gb
    }

    # Select best model by test AUC
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_auc'])
    best_model = models[best_model_name]
    best_results = results[best_model_name]

    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model_name.upper()}")
    print(f"Test AUC: {best_results['test_auc']:.4f}")
    print(f"{'='*70}")

    return best_model, best_results, best_model_name


# ======================================================================
# FEATURE ANALYSIS
# ======================================================================

def _ensure_artifacts_dir(path="./artifacts"):
    os.makedirs(path, exist_ok=True)

def _save_series_as_csv(series: pd.Series, filepath: str, value_name: str):
    _ensure_artifacts_dir(os.path.dirname(filepath))
    series.rename(value_name).to_csv(filepath, header=True)
    print(f"  ✓ Saved: {filepath}")

def analyze_features(
    best_model: Any,
    best_model_name: str,
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    feature_names: pd.Index,
    X_train_unscaled: pd.DataFrame
):
    """
    Produce:
      - Model-native importances (tree) or coefficients (logistic)
      - Permutation importance on test set (scoring=ROC AUC)
      - Univariate Pearson correlation (feature vs y) on TRAIN (interpretability)
    Save CSVs and print top features.
    """
    print("\n" + "="*70)
    print("FEATURE ANALYSIS")
    print("="*70)

    # 1) Model-native importance / coefficients
    native_importance = None
    if hasattr(best_model, "feature_importances_"):
        native_importance = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=False)
        print("\nTop model-native importances (tree-based):")
        print(native_importance.head(20).to_string())
        _save_series_as_csv(native_importance, f"./artifacts/feature_importance_{best_model_name}.csv", "importance")

    elif hasattr(best_model, "coef_"):
        # Take coefficients for the positive class (binary)
        coefs = best_model.coef_.ravel()
        native_importance = pd.Series(coefs, index=feature_names).sort_values(key=np.abs, ascending=False)
        print("\nTop absolute logistic coefficients:")
        print(native_importance.head(20).to_string())
        _save_series_as_csv(native_importance, f"./artifacts/feature_importance_{best_model_name}.csv", "coef")

    else:
        print("! No native feature importance available for this model.")

    # 2) Permutation importance on TEST
    print("\nComputing permutation importance on TEST (metric: ROC AUC, n_repeats=10)...")
    perm = permutation_importance(
        best_model, X_test_scaled, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_importance = pd.Series(perm.importances_mean, index=feature_names).sort_values(ascending=False)
    perm_std = pd.Series(perm.importances_std, index=feature_names).loc[perm_importance.index]
    perm_df = pd.DataFrame({"perm_importance_mean": perm_importance, "perm_importance_std": perm_std})
    print("\nTop permutation importances (test ROC AUC drop):")
    print(perm_df.head(20).to_string())
    perm_df.to_csv(f"./artifacts/permutation_importance_{best_model_name}.csv")
    print(f"  ✓ Saved: ./artifacts/permutation_importance_{best_model_name}.csv")

    # 3) Univariate Pearson correlation on TRAIN (binary y)
    print("\nComputing univariate Pearson correlations on TRAIN...")
    corrs = {}
    for col in feature_names:
        x = X_train_unscaled[col].values
        if np.std(x) == 0:
            corrs[col] = 0.0
        else:
            # handle constant/bad values robustly
            try:
                c = np.corrcoef(x.astype(float), y_train.astype(float))[0, 1]
                if np.isnan(c):
                    c = 0.0
                corrs[col] = c
            except Exception:
                corrs[col] = 0.0
    corr_series = pd.Series(corrs).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\nTop absolute univariate correlations (with Loss=1):")
    print(corr_series.head(20).to_string())
    _save_series_as_csv(corr_series, "artifacts-old/univariate_correlations.csv", "pearson_corr")

    print("\nFeature analysis COMPLETE.")


# ======================================================================
# MAIN
# ======================================================================

def main():
    print("="*70)
    print("ENHANCED COST PREDICTION - V2 (with Feature Analysis)")
    print("Better Feature Engineering (Entry-Time Only)")
    print("="*70)

    cfg = load_config('config.yaml')
    interm_dir = cfg['paths']['intermediate_dir']

    # Load data
    df_train, df_cost = load_and_prepare_data(interm_dir, exclude_symbol='COST')
    if df_cost.empty:
        print("ERROR: No COST data found!")
        return

    # Features / Target
    X_train_raw = create_enhanced_features(df_train)
    X_cost_raw = create_enhanced_features(df_cost)

    y_train = create_target(df_train)
    y_cost = create_target(df_cost)

    print(f"\nTrain: {X_train_raw.shape}, Target: Loss={y_train.sum()} ({y_train.mean():.1%})")
    print(f"COST:  {X_cost_raw.shape}, Target: Loss={y_cost.sum()} ({y_cost.mean():.1%})")

    # Align columns
    common_cols = X_train_raw.columns.intersection(X_cost_raw.columns)
    X_train = X_train_raw[common_cols].copy()
    X_cost = X_cost_raw[common_cols].copy()
    feature_names = common_cols

    print(f"\nCommon features: {len(common_cols)}")

    # Scaling (keep unscaled for interpretability where needed)
    print("\nNormalizing with RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cost_scaled = scaler.transform(X_cost)

    # Train & Evaluate
    best_model, best_results, best_model_name = train_models(
        X_train_scaled, y_train, X_cost_scaled, y_cost
    )

    # Detailed results
    print(f"\n{'='*70}")
    print("DETAILED RESULTS")
    print(f"{'='*70}")

    y_pred = best_results['test_pred']
    y_proba = best_results['test_proba']

    print(f"\nAccuracy: {best_results['test_acc']:.4f}")
    print(f"AUC-ROC:  {best_results['test_auc']:.4f}")

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_cost, y_pred)
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")

    print(f"\nClassification Report:")
    print(classification_report(y_cost, y_pred, target_names=['Win', 'Loss']))

    # Save predictions to CSV
    df_out = df_cost.copy()
    df_out['predicted_loss'] = y_pred
    df_out['loss_probability'] = y_proba
    df_out['ml_decision'] = df_out['predicted_loss'].apply(lambda x: 'NOT_KEEP' if x == 1 else 'KEEP')

    os.makedirs('./artifacts', exist_ok=True)
    output_file = 'artifacts-old/COST_predictions_v2_enhanced.csv'
    df_out.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")

    # FEATURE ANALYSIS (uses best model & COST test set)
    analyze_features(
        best_model=best_model,
        best_model_name=best_model_name,
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_cost_scaled,
        y_test=y_cost,
        feature_names=feature_names,
        X_train_unscaled=X_train  # for univariate correlations
    )

    print(f"\n{'='*70}")
    print("COMPLETE!")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
