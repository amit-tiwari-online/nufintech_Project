#!/usr/bin/env python3
from __future__ import annotations
import os
import glob
from typing import Tuple, Dict, Any, Optional, List

import pandas as pd
import numpy as np

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

from common.config import load_config


# ============================================================
# CONFIG & RUN TIMESTAMP
# ============================================================
TOP_N = 30
ARTIFACTS_DIR = "./artifacts"
RUN_TS = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

# brick kolonları (tamamı lag=1 kullanılacak)
BRICK_COLS: List[str] = [
    "brick_size",
    "jump_size",
    "jump_size_no_delay",
    "reversal_bricks_no_delay",
]

# Binning/transform yapılacak ana nümerik set (10 adet -> hedef ~155 feature)
CORE_NUMS = [
    "entry_cost", "margin",
    "brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay",
    "margin_to_entry_ratio", "risk_percentage",
    "brick_jump_ratio", "brick_jump_product",
]


# ============================================================
# I/O & DATA PREP
# ============================================================

def load_and_prepare_data(interm_dir: str, exclude_symbol: str = 'COST') -> Tuple[pd.DataFrame, pd.DataFrame]:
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
# HELPERS
# ============================================================

def _warn(msg: str):
    print(f"[LEAKAGE-GUARD] {msg}")

def _cfg_flag(cfg: Optional[dict], path: str, default: bool = False) -> bool:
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
# BRICK SHIFT (lag=1, per symbol & sorted by entry_date if available)
# ============================================================

def _apply_brick_shift(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'entry_date' in df.columns:
        df['entry_date'] = pd.to_datetime(df['entry_date'], errors='coerce')

    def _shift_block(block: pd.DataFrame) -> pd.DataFrame:
        if 'entry_date' in block.columns:
            block = block.sort_values('entry_date')
        for c in BRICK_COLS:
            if c in block.columns:
                block[c] = block[c].shift(1)
        return block

    if 'symbol' in df.columns:
        df = df.groupby('symbol', group_keys=False, sort=False).apply(_shift_block)
        print("[BRICK-SHIFT] Applied lag=1 per symbol.")
    else:
        df = _shift_block(df)
        print("[BRICK-SHIFT] Applied lag=1 globally (no 'symbol' column).")
    return df


# ============================================================
# FEATURE ENGINEERING (ENTRY-TIME ONLY, NO PRICE/DAY/TIME)
# ============================================================

def _safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-6) -> pd.Series:
    return a / (b.replace(0, np.nan).abs() + eps)

def _quantile_onehots(s: pd.Series, q: int = 10, prefix: str = "") -> pd.DataFrame:
    """
    Equal-frequency binning (q-tiles), one-hot encode (drop_first=True).
    Uses dataset-local quantiles (unsupervised; no leakage of labels).
    """
    try:
        cats = pd.qcut(s.replace([np.inf, -np.inf], np.nan).fillna(s.median()), q=q, duplicates='drop')
    except Exception:
        # fallback: uniform bins if qcut fails
        cats = pd.cut(s.fillna(s.median()), bins=q)
    dummies = pd.get_dummies(cats, prefix=prefix, drop_first=True)
    return dummies

def create_enhanced_features(df: pd.DataFrame, cfg: Optional[dict] = None) -> pd.DataFrame:
    """
    Goal: ~155 features, no price/day/time, bricks lagged, no label leakage.
    """
    print("Creating enhanced features (entry-time only, NO time/price, bricks lagged)...")

    # 0) Brick lag
    df_eff = _apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # Flags (we actually do NOT use close/open at all here)
    use_delay_loss = _cfg_flag(cfg, "features.assume_delay_loss_entry_estimate", False)

    # -------------------------
    # BASE NUMERICS (no price)
    # -------------------------
    if 'entry_cost' in df_eff.columns:
        feats['entry_cost'] = df_eff['entry_cost']
        feats['entry_cost_log'] = np.log1p(df_eff['entry_cost'].clip(lower=0))
    else:
        _warn("Missing 'entry_cost' — some transforms/ratios will be zeroed.")
        feats['entry_cost'] = 0.0
        feats['entry_cost_log'] = 0.0

    if 'margin' in df_eff.columns:
        feats['margin'] = df_eff['margin']
        feats['margin_log'] = np.log1p(df_eff['margin'].clip(lower=0))
    else:
        feats['margin'] = 0.0
        feats['margin_log'] = 0.0

    # brick strategy knobs (lagged)
    for c in BRICK_COLS:
        if c in df_eff.columns:
            feats[c] = df_eff[c]
        else:
            feats[c] = 0.0

    # delay_loss (opsiyonel, entry-time estimate olduğunu *sen* garanti ediyorsan)
    if 'delay_loss' in df_eff.columns and use_delay_loss:
        feats['delay_loss'] = df_eff['delay_loss']
        feats['delay_loss_abs'] = df_eff['delay_loss'].abs()

    # Derived ratios (entry-only)
    feats['margin_to_entry_ratio'] = _safe_div(feats['margin'], feats['entry_cost'] + 1.0)
    feats['risk_percentage'] = (_safe_div(feats['margin'], feats['entry_cost']) * 100).clip(-100, 100)

    feats['brick_jump_ratio'] = _safe_div(feats['brick_size'], feats['jump_size'] + 0.1)
    feats['brick_jump_product'] = feats['brick_size'] * feats['jump_size']

    # -------------------------
    # POLYNOMIALS (degree 2 & 3) — only on 4 columns -> 8 features
    # -------------------------
    for col in ['entry_cost', 'margin', 'brick_size', 'jump_size']:
        feats[f'{col}_squared'] = feats[col] ** 2
        feats[f'{col}_cubed']   = feats[col] ** 3

    # -------------------------
    # INTERACTIONS (15 seçilmiş çarpım)
    # -------------------------
    inter_pairs = [
        ('brick_size', 'jump_size'),
        ('brick_size', 'margin'),
        ('jump_size', 'margin'),
        ('jump_size', 'margin_to_entry_ratio'),
        ('brick_size', 'margin_to_entry_ratio'),
        ('brick_size', 'risk_percentage'),
        ('jump_size', 'risk_percentage'),
        ('jump_size_no_delay', 'brick_size'),
        ('jump_size_no_delay', 'margin'),
        ('reversal_bricks_no_delay', 'brick_size'),
        ('reversal_bricks_no_delay', 'jump_size'),
        ('brick_jump_ratio', 'margin_to_entry_ratio'),
        ('brick_jump_product', 'margin_to_entry_ratio'),
        ('brick_jump_product', 'risk_percentage'),
        ('brick_size', 'brick_jump_ratio'),
    ]
    for a, b in inter_pairs:
        feats[f'{a}__x__{b}'] = feats[a] * feats[b]

    # -------------------------
    # MONOTONIC/NONLINEAR TRANSFORMS (10 kolon x 3 = 30)
    # -------------------------
    def _sqrt_pos(s: pd.Series) -> pd.Series:
        return np.sqrt(np.clip(s, a_min=0, a_max=None))

    def _reciprocal_clip(s: pd.Series, eps=1e-6) -> pd.Series:
        return 1.0 / (s.abs() + eps)

    def _tanh_zscore(s: pd.Series) -> pd.Series:
        m = s.mean()
        sd = s.std() if s.std() > 0 else 1.0
        return np.tanh((s - m) / (sd + 1e-6))

    for col in CORE_NUMS:
        if col not in feats.columns:
            feats[col] = 0.0  # make sure exists
        feats[f'{col}__sqrt'] = _sqrt_pos(feats[col])
        feats[f'{col}__inv_abs'] = _reciprocal_clip(feats[col])
        feats[f'{col}__tanh_z'] = _tanh_zscore(feats[col])

    # -------------------------
    # QUANTILE BIN ONE-HOTS (10 kolon x 9 dummy = 90)
    # -------------------------
    bin_dfs = []
    for col in CORE_NUMS:
        dummies = _quantile_onehots(feats[col], q=10, prefix=f'{col}__q')
        bin_dfs.append(dummies)
    if bin_dfs:
        feats = pd.concat([feats] + bin_dfs, axis=1)

    # -------------------------
    # CATEGORICALS (optional), no time-based cats
    # -------------------------
    if 'quadrant' in df_eff.columns:
        qd = pd.get_dummies(df_eff['quadrant'], prefix='quadrant', drop_first=True)
        feats = pd.concat([feats, qd], axis=1)
    if 'desc' in df_eff.columns:
        dd = pd.get_dummies(df_eff['desc'], prefix='desc', drop_first=True)
        feats = pd.concat([feats, dd], axis=1)
    if 'signal' in df_eff.columns:
        feats['signal'] = df_eff['signal']

    # Final cleanup
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"  Created {feats.shape[1]} features")
    return feats


def create_target(df: pd.DataFrame) -> pd.Series:
    if 'pnl' not in df.columns:
        raise ValueError("Cannot find target variable (pnl)")
    return (df['pnl'] < 0).astype(int)


# ============================================================
# ALIGN & MODELS
# ============================================================

def align_xy(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    common_idx = X.index.intersection(y.index)
    X2 = X.loc[common_idx]
    y2 = y.loc[common_idx]
    mask = ~y2.isna()
    X2 = X2.loc[mask]
    y2 = y2.loc[mask]
    print(f"[ALIGN] X: {len(X)} -> {len(X2)}, y: {len(y)} -> {len(y2)}")
    assert len(X2) == len(y2)
    return X2, y2

def train_models(X_train, y_train, X_test, y_test):
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)

    models: Dict[str, Any] = {}
    results: Dict[str, Dict[str, Any]] = {}

    # 1) Logistic Regression
    print("\n1. Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced', C=0.1)
    lr.fit(X_train, y_train)

    y_train_pred_lr  = lr.predict(X_train)
    y_train_proba_lr = lr.predict_proba(X_train)[:, 1]
    y_test_pred_lr   = lr.predict(X_test)
    y_test_proba_lr  = lr.predict_proba(X_test)[:, 1]

    train_acc_lr = (y_train_pred_lr == y_train).mean()
    train_auc_lr = roc_auc_score(y_train, y_train_proba_lr)
    test_acc_lr  = (y_test_pred_lr  == y_test ).mean()
    test_auc_lr  = roc_auc_score(y_test,  y_test_proba_lr)

    print(f"   Train: Acc={train_acc_lr:.4f}, AUC={train_auc_lr:.4f}")
    print(f"   Test:  Acc={test_acc_lr:.4f},  AUC={test_auc_lr:.4f}")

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
    y_test_pred_rf  = rf.predict(X_test)
    y_test_proba_rf = rf.predict_proba(X_test)[:, 1]
    test_acc_rf = (y_test_pred_rf == y_test).mean()
    test_auc_rf = roc_auc_score(y_test, y_test_proba_rf)
    print(f"   Test:  Acc={test_acc_rf:.4f},  AUC={test_auc_rf:.4f}")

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
    y_test_pred_gb  = gb.predict(X_test)
    y_test_proba_gb = gb.predict_proba(X_test)[:, 1]
    test_acc_gb = (y_test_pred_gb == y_test).mean()
    test_auc_gb = roc_auc_score(y_test, y_test_proba_gb)
    print(f"   Test:  Acc={test_acc_gb:.4f},  AUC={test_auc_gb:.4f}")

    models['gradient_boosting'] = gb
    results['gradient_boosting'] = {
        'test_pred': y_test_pred_gb,
        'test_proba': y_test_proba_gb,
        'test_acc': test_acc_gb,
        'test_auc': test_auc_gb
    }

    best_model_name = max(results.keys(), key=lambda k: results[k]['test_auc'])
    best_model = models[best_model_name]
    best_results = results[best_model_name]
    print(f"\n{'='*70}\nBEST MODEL: {best_model_name.upper()} | Test AUC: {best_results['test_auc']:.4f}\n{'='*70}")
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
    _ensure_artifacts_dir(os.path.dirname(outfile))
    s = series.dropna().copy()
    if s.empty:
        print(f"! Skip plot (empty): {outfile}")
        return

    s_top = s.sort_values(ascending=True).tail(TOP_N)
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
# FEATURE ANALYSIS (+ VIS) — composite univariate score
# ============================================================

def _normalize_01(x: pd.Series) -> pd.Series:
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-12:
        return pd.Series(np.zeros_like(x), index=x.index)
    return (x - mn) / (mx - mn)

def _rank_uniform(x: pd.Series) -> pd.Series:
    # rank -> (0,1] uniform to spread visually
    r = rankdata(x, method='average')
    return pd.Series(r / (len(x) + 1.0), index=x.index)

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
    print("\n" + "="*70)
    print("FEATURE ANALYSIS")
    print("="*70)

    # 1) Native importances/coeffs
    if hasattr(best_model, "feature_importances_"):
        native = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=False)
        _save_series_as_csv(native, f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}_{RUN_TS}.csv", "importance")
        _barh_plot(native, f"Feature Importance (native) - {best_model_name}",
                   f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}_{RUN_TS}.png", "importance")
    elif hasattr(best_model, "coef_"):
        coefs = pd.Series(best_model.coef_.ravel(), index=feature_names)
        abs_sorted = coefs.abs().sort_values(ascending=False)
        _save_series_as_csv(abs_sorted, f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}_{RUN_TS}.csv", "abs_coef")
        _barh_plot(abs_sorted, f"Logistic |Coefficients| - {best_model_name}",
                   f"{ARTIFACTS_DIR}/feature_importance_{best_model_name}_{RUN_TS}.png", "|coefficient|")
    else:
        print("! No native feature importance available for this model.")

    # 2) Permutation importance on TEST (AUC)
    perm = permutation_importance(best_model, X_test_scaled, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    perm_mean = pd.Series(perm.importances_mean, index=feature_names)
    perm_std  = pd.Series(perm.importances_std,  index=feature_names)
    perm_df   = pd.DataFrame({"perm_importance_mean": perm_mean, "perm_importance_std": perm_std}) \
                    .sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(f"{ARTIFACTS_DIR}/permutation_importance_{best_model_name}_{RUN_TS}.csv")
    _barh_plot(perm_mean, f"Permutation Importance (ROC AUC) - {best_model_name}",
               f"{ARTIFACTS_DIR}/permutation_importance_{best_model_name}_{RUN_TS}.png",
               "AUC Δ (mean)", err=perm_std)

    # 3) Univariate — Pearson, Spearman, Mutual Info -> composite
    yv = y_train.astype(float).values
    pearson_abs = {}
    spearman_abs = {}
    for col in feature_names:
        x = X_train_unscaled[col].astype(float).values
        if np.std(x) == 0:
            pearson_abs[col] = 0.0
            spearman_abs[col] = 0.0
            continue
        # Pearson
        c = np.corrcoef(x, yv)[0, 1]
        pearson_abs[col] = 0.0 if np.isnan(c) else float(abs(c))
        # Spearman
        xr = rankdata(x)
        rho = np.corrcoef(xr, yv)[0, 1]
        spearman_abs[col] = 0.0 if np.isnan(rho) else float(abs(rho))

    pearson_s = pd.Series(pearson_abs)
    spearman_s = pd.Series(spearman_abs)

    # Mutual Information (nonlinear) — discretize target is fine
    try:
        mi_vals = mutual_info_classif(X_train_unscaled[feature_names].astype(float), y_train.astype(int), random_state=42)
        mi_s = pd.Series(mi_vals, index=feature_names)
    except Exception:
        mi_s = pd.Series(0.0, index=feature_names)

    # Normalize each to [0,1], then average
    p_n = _normalize_01(pearson_s)
    s_n = _normalize_01(spearman_s)
    m_n = _normalize_01(mi_s)

    composite = (p_n + s_n + m_n) / 3.0

    # rank-uniform for nicer spacing in the bar chart
    composite_rank = _rank_uniform(composite)

    # save & plot both raw composite and rank-normalized
    comp_df = pd.DataFrame({
        "pearson_abs": pearson_s,
        "spearman_abs": spearman_s,
        "mutual_info": mi_s,
        "composite_01": composite,
        "composite_rank01": composite_rank
    }).sort_values("composite_01", ascending=False)

    comp_df.to_csv(f"{ARTIFACTS_DIR}/univariate_scores_{RUN_TS}.csv")
    _barh_plot(comp_df["composite_rank01"],
               "Univariate Composite (rank-normalized) — more even spread",
               f"{ARTIFACTS_DIR}/univariate_composite_rank_{RUN_TS}.png",
               "score (0..1)")

    _barh_plot(comp_df["composite_01"],
               "Univariate Composite (normalized)",
               f"{ARTIFACTS_DIR}/univariate_composite_{RUN_TS}.png",
               "score (0..1)")

    print("\nFeature analysis COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():
    print("="*70)
    print("ENHANCED COST PREDICTION — ~155 features, NO time/price, bricks lagged, no leakage")
    print("="*70)

    cfg = load_config('config.yaml')
    interm_dir = cfg['paths']['intermediate_dir']

    df_train, df_cost = load_and_prepare_data(interm_dir, exclude_symbol='COST')
    if df_cost.empty:
        print("ERROR: No COST data found!")
        return

    # Features / Target
    X_train_raw = create_enhanced_features(df_train, cfg=cfg)
    X_cost_raw  = create_enhanced_features(df_cost,  cfg=cfg)

    y_train = create_target(df_train)
    y_cost  = create_target(df_cost)

    # Kolon kesişimi
    common_cols = X_train_raw.columns.intersection(X_cost_raw.columns)
    X_train = X_train_raw[common_cols].copy()
    X_cost  = X_cost_raw[common_cols].copy()
    feature_names = common_cols

    # Index hizalama
    X_train, y_train = align_xy(X_train, y_train)
    X_cost,  y_cost  = align_xy(X_cost,  y_cost)

    print(f"\nTrain X: {X_train.shape}, y: {y_train.shape}")
    print(f"COST  X: {X_cost.shape},  y: {y_cost.shape}")
    print(f"Total features: {len(feature_names)}  (target: ~150-156)")

    # Scale
    print("\nNormalizing with RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cost_scaled  = scaler.transform(X_cost)

    # Train & Evaluate
    best_model, best_results, best_model_name = train_models(
        X_train_scaled, y_train.values, X_cost_scaled, y_cost.values
    )

    # Detailed results
    print(f"\n{'='*70}\nDETAILED RESULTS\n{'='*70}")
    y_pred  = best_results['test_pred']
    y_proba = best_results['test_proba']
    print(f"Accuracy: {best_results['test_acc']:.4f}")
    print(f"AUC-ROC:  {best_results['test_auc']:.4f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_cost, y_pred)
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")

    print("\nClassification Report:")
    print(classification_report(y_cost, y_pred, target_names=['Win', 'Loss']))

    # Save predictions (timestamped)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df_out = df_cost.loc[X_cost.index].copy()
    df_out['predicted_loss']   = y_pred
    df_out['loss_probability'] = y_proba
    df_out['ml_decision']      = df_out['predicted_loss'].apply(lambda x: 'NOT_KEEP' if x == 1 else 'KEEP')

    output_file = f'{ARTIFACTS_DIR}/COST_predictions_v2_enhanced_{RUN_TS}.csv'
    df_out.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")

    # Feature Analysis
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

    print(f"\n{'='*70}\nCOMPLETE!\n{'='*70}")


if __name__ == '__main__':
    main()
