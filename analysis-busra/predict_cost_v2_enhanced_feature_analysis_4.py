#!/usr/bin/env python3
from __future__ import annotations
import os
import glob
from typing import Tuple, Dict, Any, Optional

import pandas as pd
import numpy as np

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.inspection import permutation_importance

import matplotlib
matplotlib.use("Agg")  # headless ortamlar için
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

from common.config import load_config


# ============================================================
# CONFIG
# ============================================================
TOP_N = 30  # görselleştirmelerde gösterilecek üst özellik sayısı
ARTIFACTS_DIR = "./artifacts"


# ============================================================
# I/O & DATA PREP
# ============================================================

def load_and_prepare_data(interm_dir: str, exclude_symbol: str = 'COST') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load data and separate COST from other symbols."""
    files = sorted(glob.glob(os.path.join(interm_dir, '*.csv')))
    files = [f for f in files if 'features_' not in os.path.basename(f)]

    train_files, test_files = [], []
    for f in files:
        (test_files if exclude_symbol in os.path.basename(f) else train_files).append(f)

    train_frames = [pd.read_csv(f, index_col=0) for f in train_files]
    df_train = pd.concat(train_frames, axis=0, ignore_index=True)

    test_frames = [pd.read_csv(f, index_col=0) for f in test_files]
    df_test = pd.concat(test_frames, axis=0, ignore_index=True) if test_frames else pd.DataFrame()

    print(f"\n{'='*70}")
    print(f"Training data: {len(df_train)} rows from {len(train_files)} files")
    print(f"Test data (COST): {len(df_test)} rows from {len(test_files)} files")
    print(f"{'='*70}\n")
    return df_train, df_test


# ============================================================
# LEAKAGE GUARD HELPERS
# ============================================================

def _warn(msg: str):
    print(f"[LEAKAGE-GUARD] {msg}")

def _cfg_flag(cfg: Optional[dict], path: str, default: bool = False) -> bool:
    """
    path like "features.assume_close_cost_expected"
    """
    if cfg is None:
        return default
    cur: Any = cfg
    for p in path.split('.'):
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return bool(cur)


# ============================================================
# FEATURE ENGINEERING (ENTRY-TIME ONLY, NO TEMPORAL)
# ============================================================

def create_enhanced_features(df: pd.DataFrame, cfg: Optional[dict] = None) -> pd.DataFrame:
    """
    Create enhanced features from entry-time data ONLY.
    STRICT: No temporal/calendar features.
    Leakage-guard: close_cost & delay_loss gibi muğlak alanlar varsayılan olarak kapalı.
    Açmak için config:
      features.assume_close_cost_expected: true
      features.assume_delay_loss_entry_estimate: true
    """
    print("Creating enhanced features (entry-time only, NO temporal, leakage-guard on)...")
    features = pd.DataFrame(index=df.index)

    # Konfig bayrakları
    use_close_cost = _cfg_flag(cfg, "features.assume_close_cost_expected", False)
    use_delay_loss = _cfg_flag(cfg, "features.assume_delay_loss_entry_estimate", False)

    # 1) Basic entry features (güvenli)
    if 'entry_cost' in df.columns:
        features['entry_cost'] = df['entry_cost']
        features['entry_cost_log'] = np.log1p(df['entry_cost'].clip(lower=0))
    else:
        _warn("Missing 'entry_cost' — some ratios will be zeroed.")

    if 'margin' in df.columns:
        features['margin'] = df['margin']
        features['margin_log'] = np.log1p(df['margin'].clip(lower=0))

    if 'open_cost' in df.columns:
        features['open_cost'] = df['open_cost']
        features['open_cost_abs'] = df['open_cost'].abs()

    # 2) Strategy parameters (güvenli varsayım)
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

    # 3) Muğlak alan: delay_loss (varsayılan kapalı)
    if 'delay_loss' in df.columns:
        if use_delay_loss:
            features['delay_loss'] = df['delay_loss']
            features['delay_loss_abs'] = df['delay_loss'].abs()
        else:
            _warn("Dropping 'delay_loss' because features.assume_delay_loss_entry_estimate=False")

    # 4) Derived ratios (entry-time calculable)
    if 'margin' in df.columns and 'entry_cost' in df.columns:
        features['margin_to_entry_ratio'] = df['margin'] / (df['entry_cost'].abs() + 1.0)
        features['risk_percentage'] = (df['margin'] / df['entry_cost'].abs() * 100).clip(-100, 100)
    else:
        features['margin_to_entry_ratio'] = 0.0
        features['risk_percentage'] = 0.0

    if 'brick_size' in df.columns and 'jump_size' in df.columns:
        features['brick_jump_ratio'] = df['brick_size'] / (df['jump_size'] + 0.1)
        features['brick_jump_product'] = df['brick_size'] * df['jump_size']
    else:
        features['brick_jump_ratio'] = 0.0
        features['brick_jump_product'] = 0.0

    # 5) open vs close ilişkileri — sadece close_cost entry-time tahminiyse aç
    if use_close_cost and ('close_cost' in df.columns):
        features['close_cost'] = df['close_cost']
        features['close_cost_abs'] = df['close_cost'].abs()

        if 'open_cost' in df.columns:
            features['open_close_diff'] = df['open_cost'] - df['close_cost']
            features['open_close_ratio'] = df['open_cost'] / (df['close_cost'].abs() + 0.01)
            features['open_close_sum'] = df['open_cost'] + df['close_cost']
    else:
        if 'close_cost' in df.columns and not use_close_cost:
            _warn("Dropping 'close_cost' & derived features (open_close_*) because "
                  "features.assume_close_cost_expected=False")

    # 6) Categorical encodings
    if 'quadrant' in df.columns:
        quadrant_dummies = pd.get_dummies(df['quadrant'], prefix='quadrant', drop_first=True)
        features = pd.concat([features, quadrant_dummies], axis=1)

    if 'desc' in df.columns:
        desc_dummies = pd.get_dummies(df['desc'], prefix='desc', drop_first=True)
        features = pd.concat([features, desc_dummies], axis=1)

    if 'signal' in df.columns:
        features['signal'] = df['signal']

    # 7) Interactions (sadece güvenli kombinasyonlar)
    if 'margin_to_entry_ratio' in features.columns and 'brick_size' in features.columns:
        features['risk_brick_interaction'] = features['margin_to_entry_ratio'] * features['brick_size']

    # 8) Polynomials
    for col in ['entry_cost', 'margin', 'brick_size', 'jump_size']:
        if col in features.columns:
            features[f'{col}_squared'] = features[col] ** 2
            features[f'{col}_cubed'] = features[col] ** 3

    # Final cleaning
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"  Created {len(features.columns)} features")
    print("  All entry-time only (NO temporal) - Leakage guard applied!")
    return features


def create_target(df: pd.DataFrame) -> pd.Series:
    """Create target variable: 1 if loss (pnl < 0), 0 otherwise."""
    if 'pnl' not in df.columns:
        raise ValueError("Cannot find target variable (pnl)")
    return (df['pnl'] < 0).astype(int)


# ============================================================
# MODEL TRAINING
# ============================================================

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


# ============================================================
# UTILS: ARTIFACTS & PLOTS
# ============================================================

def _ensure_artifacts_dir(path=ARTIFACTS_DIR):
    os.makedirs(path, exist_ok=True)

def _save_series_as_csv(series: pd.Series, filepath: str, value_name: str):
    _ensure_artifacts_dir(os.path.dirname(filepath))
    series.rename(value_name).to_csv(filepath, header=True)
    print(f"  ✓ Saved: {filepath}")

def _barh_plot(series: pd.Series, title: str, outfile: str, xlabel: str, err: pd.Series | None = None):
    """
    Horizontal bar plot for top-N of a Series (descending by value).
    Optionally draws error bars if 'err' is provided (aligned by index).
    """
    _ensure_artifacts_dir(os.path.dirname(outfile))
    s = series.dropna().copy()
    if s.empty:
        print(f"! Skip plot (empty): {outfile}")
        return

    s_top = s.sort_values(ascending=True).tail(TOP_N)  # ascending True for horizontal order (small->big)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(s_top))))
    y_pos = np.arange(len(s_top))
    values = s_top.values
    labels = s_top.index.astype(str)

    if err is not None:
        err_aligned = err.reindex(s_top.index).values
        ax.barh(y_pos, values, xerr=err_aligned, alpha=0.9)
    else:
        ax.barh(y_pos, values, alpha=0.9)

    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    print(f"  ✓ Plot saved: {outfile}")


# ============================================================
# FEATURE ANALYSIS (+ VIS)
# ============================================================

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
      - Model-native importances (tree) or coefficients (logistic, abs)
      - Permutation importance on test set (ROC AUC)
      - Univariate Pearson correlation on TRAIN
    Save CSVs + PNG plots and print top features.
    """
    print("\n" + "="*70)
    print("FEATURE ANALYSIS")
    print("="*70)

    # 1) Native importances/coeffs
    if hasattr(best_model, "feature_importances_"):
        native = pd.Series(best_model.feature_importances_, index=feature_names)
        native_sorted = native.sort_values(ascending=False)
        print("\nTop model-native importances (tree-based):")
        print(native_sorted.head(TOP_N).to_string())
        _save_series_as_csv(native_sorted, f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}.csv", "importance")
        _barh_plot(
            native, title=f"Feature Importance (native) - {best_model_name}",
            outfile=f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}.png",
            xlabel="importance"
        )
    elif hasattr(best_model, "coef_"):
        coefs = pd.Series(best_model.coef_.ravel(), index=feature_names)
        native_abs_sorted = coefs.abs().sort_values(ascending=False)
        print("\nTop absolute logistic coefficients:")
        print(native_abs_sorted.head(TOP_N).to_string())
        _save_series_as_csv(native_abs_sorted, f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}.csv", "abs_coef")
        _barh_plot(
            native_abs_sorted,
            title=f"Logistic |Coefficients| - {best_model_name}",
            outfile=f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}.png",
            xlabel="|coefficient|"
        )
    else:
        print("! No native feature importance available for this model.")

    # 2) Permutation importance on TEST
    print("\nComputing permutation importance on TEST (ROC AUC, n_repeats=10)...")
    perm = permutation_importance(
        best_model, X_test_scaled, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_mean = pd.Series(perm.importances_mean, index=feature_names)
    perm_std = pd.Series(perm.importances_std, index=feature_names)
    perm_df = pd.DataFrame({"perm_importance_mean": perm_mean, "perm_importance_std": perm_std}) \
                .sort_values("perm_importance_mean", ascending=False)
    print("\nTop permutation importances:")
    print(perm_df.head(TOP_N).to_string())
    perm_df.to_csv(f"{ARTIFACTS_DIR}/permutation_importance_{best_model_name}.csv")
    print(f"  ✓ Saved: {ARTIFACTS_DIR}/permutation_importance_{best_model_name}.csv")

    _barh_plot(
        perm_mean,
        title=f"Permutation Importance (ROC AUC) - {best_model_name}",
        outfile=f"{ARTIFACTS_DIR}/permutation_importance_{best_model_name}.png",
        xlabel="AUC Δ (mean)",
        err=perm_std
    )

    # 3) Univariate Pearson correlation on TRAIN
    print("\nComputing univariate Pearson correlations on TRAIN...")
    corrs: Dict[str, float] = {}
    yv = y_train.astype(float).values
    for col in feature_names:
        xv = X_train_unscaled[col].astype(float).values
        if np.std(xv) == 0:
            corrs[col] = 0.0
            continue
        c = np.corrcoef(xv, yv)[0, 1]
        corrs[col] = 0.0 if np.isnan(c) else float(c)
    corr_series = pd.Series(corrs).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\nTop absolute univariate correlations (with Loss=1):")
    print(corr_series.head(TOP_N).to_string())
    _save_series_as_csv(corr_series, f"{ARTIFACTS_DIR}/univariate_correlations.csv", "pearson_corr")
    _barh_plot(
        corr_series.abs(),
        title="Univariate |Correlation| with Loss",
        outfile=f"{ARTIFACTS_DIR}/univariate_correlations.png",
        xlabel="|Pearson r|"
    )

    print("\nFeature analysis COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():
    print("="*70)
    print("ENHANCED COST PREDICTION - V2 (NO TEMPORAL) + Feature Analysis + Visualization")
    print("Better Feature Engineering (Entry-Time Only, no calendar/time fields)")
    print("="*70)

    cfg = load_config('config.yaml')
    interm_dir = cfg['paths']['intermediate_dir']

    # Load data
    df_train, df_cost = load_and_prepare_data(interm_dir, exclude_symbol='COST')
    if df_cost.empty:
        print("ERROR: No COST data found!")
        return

    # Features / Target (LEAKAGE-GUARD'LI)
    X_train_raw = create_enhanced_features(df_train, cfg=cfg)
    X_cost_raw  = create_enhanced_features(df_cost,  cfg=cfg)

    y_train = create_target(df_train)
    y_cost = create_target(df_cost)

    print(f"\nTrain: {X_train_raw.shape}, Target: Loss={y_train.sum()} ({y_train.mean():.1%})")
    print(f"COST:  {X_cost_raw.shape}, Target: Loss={y_cost.sum()} ({y_cost.mean():.1%})")

    # Align columns
    common_cols = X_train_raw.columns.intersection(X_cost_raw.columns)
    X_train = X_train_raw[common_cols].copy()
    X_cost  = X_cost_raw[common_cols].copy()
    feature_names = common_cols
    print(f"\nCommon features: {len(common_cols)}")

    # Scale
    print("\nNormalizing with RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cost_scaled  = scaler.transform(X_cost)

    # Train & Evaluate
    best_model, best_results, best_model_name = train_models(
        X_train_scaled, y_train, X_cost_scaled, y_cost
    )

    # Detailed results
    print(f"\n{'='*70}")
    print("DETAILED RESULTS")
    print(f"{'='*70}")

    y_pred  = best_results['test_pred']
    y_proba = best_results['test_proba']

    print(f"\nAccuracy: {best_results['test_acc']:.4f}")
    print(f"AUC-ROC:  {best_results['test_auc']:.4f}")

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_cost, y_pred)
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")

    print(f"\nClassification Report:")
    print(classification_report(y_cost, y_pred, target_names=['Win', 'Loss']))

    # Save predictions
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df_out = df_cost.copy()
    df_out['predicted_loss']    = y_pred
    df_out['loss_probability']  = y_proba
    df_out['ml_decision']       = df_out['predicted_loss'].apply(lambda x: 'NOT_KEEP' if x == 1 else 'KEEP')

    output_file = f'{ARTIFACTS_DIR}/COST_predictions_v2_enhanced.csv'
    df_out.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")

    # Feature Analysis (+ PNG plots)
    analyze_features(
        best_model=best_model,
        best_model_name=best_model_name,
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_cost_scaled,
        y_test=y_cost,
        feature_names=feature_names,
        X_train_unscaled=X_train
    )

    print(f"\n{'='*70}")
    print("COMPLETE!")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
