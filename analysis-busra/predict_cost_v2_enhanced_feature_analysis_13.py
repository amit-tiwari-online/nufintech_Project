#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grid Experiments: 1-, 2-, 3-, 4-Ticker Training (strict no-leakage, bricks+gamma lagged)
+ Detailed Feature Analysis & Plots (per split and combined)
+ Per-combination labeling (each train set produces its own labels)

Pipeline hygiene
----------------
- Entry-time-only features (no price/day/time).
- All brick knobs and gamma are lagged by 1 (previous bars only).
- desc_* and signal are excluded from MODEL INPUTS (kept only for analysis).
- Quantile-bin one-hots are computed per symbol; later we UNIFY the feature
  space across symbols (union + reindex fill_value=0) to avoid schema drift.
- SelectKBest(mutual_info) is FIT ONLY ON TRAIN, then TRANSFORM on every TEST.
- RandomForest is regularized (depth, leaf size, max_features, class_weight).

Experiments
-----------
For every k in {1,2,3,4} (bounded by number of symbols):
  - For every combination of 'k' training tickers:
      * Fit selector on TRAIN, fit RF on selected space.
      * Evaluate on each ticker (test on ALL), save metrics + predictions.
      * Save a combined "ALL" metrics report.
      * Produce feature analysis (native, permutation on TEST, univariate on TRAIN) + ROC plots.
      * Label ALL symbols with THIS combo's model (no leakage thresholds).
Outputs are saved in ARTIFACTS_DIR/grid_{RUN_TS}/<train_combo>/...

We can also fit on ALL tickers and label ALL rows (for batch labeling),
and generate a global feature analysis for that full-train model.

Notes
-----
- Structure/Flow features (compression, curvature, risk-alignment, chaos entropy, regime one-hots)
  and GammaFlow features (oscillator, peaks/troughs, direction, zone, crossovers) are built ONLY from
  **lagged** bricks/margins and gamma distance. Zero leakage; no price/day/time.
"""

from __future__ import annotations
import os
import re
import glob
import itertools
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix, roc_curve
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ----------------- CONFIG -----------------
DATA_DIR = "./data/intermediate"
ARTIFACTS_DIR = "./artifacts"
RUN_TS = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

# Target & identifiers
TARGET_COL = "pnl"       # label: Loss=1 if pnl < 0 else 0
SYMBOL_COL = "symbol"
DATE_COL = "entry_date"  # only for sorting before lagging (NOT a feature)

# Columns (inputs that we safely allow if present)
GAMMA_COL = "gamma_flip_strike_perc"   # will be lagged; turned into oscillator & events

# Feature-space controls
K_FEATURES = 120         # SelectKBest dimension (train-only)
TOP_Q = 10               # quantile bins for per-symbol one-hots
EPS = 1e-6               # numerical stability for divisions/logs
TOP_N_PLOT = 30          # number of top items shown in barh plots

# RandomForest hyperparams (regularized)
RF_PARAMS = dict(
    n_estimators=600,
    max_depth=8,
    min_samples_leaf=20,
    max_features=0.25,
    class_weight="balanced",
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

# Exclude these from model inputs (kept for analysis only)
EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL = True

# Brick columns to always lag by 1
BRICK_COLS = ["brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay"]

# -----------------------------------------------------------
# ==================== UTILS ====================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def parse_symbol_from_filename(path: str) -> Optional[str]:
    """
    Extract a ticker from filenames like 'AMZN_2023-...csv'.
    Accept only leading uppercase ticker (2-6 A-Z chars).
    """
    base = os.path.basename(path)
    m = re.match(r"^([A-Z]{2,6})[_\-\.]", base)
    return m.group(1) if m else None

def safe_read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def load_all_tickers(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Load every csv-ish file in data_dir and group by symbol.
    Adds a 'symbol' column on the fly.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.*")))
    files = [f for f in files if any(f.lower().endswith(ext) for ext in [".csv", ".ren", ".renl", ".txt"])]

    ticker_frames: Dict[str, List[pd.DataFrame]] = {}
    for f in files:
        sym = parse_symbol_from_filename(f)
        if not sym:
            print(f"[SKIP] No ticker inferred: {os.path.basename(f)}")
            continue
        try:
            df = safe_read_csv(f)
        except Exception as e:
            print(f"[WARN] Skipping {f}: {e}")
            continue
        df[SYMBOL_COL] = sym
        ticker_frames.setdefault(sym, []).append(df)

    out: Dict[str, pd.DataFrame] = {}
    for sym, frames in ticker_frames.items():
        cat = pd.concat(frames, axis=0, ignore_index=True)
        out[sym] = cat
        print(f"Loaded {sym}: {len(cat):,} rows from {len(frames)} file(s).")
    return out

# -----------------------------------------------------------
# ========== LEAKAGE-SAFE FEATURE ENGINEERING ==========

def _apply_brick_shift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag all BRICK_COLS and GAMMA_COL by 1 within each symbol (sorted by DATE_COL if present).
    This ensures we only use information from previous bars at entry time.
    """
    df = df.copy()
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    def _shift_block(block: pd.DataFrame) -> pd.DataFrame:
        if DATE_COL in block.columns:
            block = block.sort_values(DATE_COL)
        for c in BRICK_COLS + [GAMMA_COL]:
            if c in block.columns:
                block[c] = block[c].shift(1)
        return block

    if SYMBOL_COL in df.columns:
        df = df.groupby(SYMBOL_COL, group_keys=False, sort=False).apply(_shift_block)
    else:
        df = _shift_block(df)
    return df

def _safe_div_num(a: pd.Series, b: pd.Series, eps: float = EPS) -> pd.Series:
    return a / (b.replace(0, np.nan).abs() + eps)

def _quantile_onehots(s: pd.Series, q: int = TOP_Q, prefix: str = "") -> pd.DataFrame:
    """
    Per-symbol equal-frequency binning (q-tiles) -> one-hot (drop_first).
    Unified across symbols later (union + reindex).
    """
    s = s.replace([np.inf, -np.inf], np.nan)
    fillv = s.median() if np.isfinite(s.median()) else 0.0
    s = s.fillna(fillv)
    try:
        cats = pd.qcut(s, q=q, duplicates="drop")
    except Exception:
        cats = pd.cut(s, bins=q)
    return pd.get_dummies(cats, prefix=prefix, drop_first=True)

def _sign(x: pd.Series) -> pd.Series:
    return np.sign(x.fillna(0.0))

def _entropy_of_vec(vec: pd.DataFrame, prefix: str) -> pd.Series:
    """
    Shannon entropy over row-wise mini-histograms (3 bins, fixed edges via pooled quantiles).
    Assumes 'vec' columns are lagged-only (no future info).
    """
    X = vec.replace([np.inf, -np.inf], np.nan).fillna(method="ffill").fillna(method="bfill")
    pooled = X.values.ravel()
    if np.isfinite(pooled).any():
        q1, q2 = np.nanpercentile(pooled, [33.3, 66.7])
    else:
        q1, q2 = (0.0, 0.0)
    bins = [-np.inf, q1, q2, np.inf]
    codes = {c: np.digitize(X[c].values, bins) for c in X.columns}
    codes = np.vstack([codes[c] for c in X.columns]).T
    n = codes.shape[0]
    ent = np.zeros(n, dtype=float)
    for i in range(n):
        counts = np.bincount(codes[i], minlength=5)[1:4].astype(float)
        p = counts / (counts.sum() + EPS)
        ent[i] = -(p * (np.log(p + EPS))).sum()
    return pd.Series(ent, index=X.index, name=f"{prefix}__entropy")

# --------- GammaFlow Features (from lagged gamma distance) ---------

def _build_gamma_features(feats: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive gamma-structure features from the **lagged** gamma distance column.
    """
    g = raw_df[GAMMA_COL] if GAMMA_COL in raw_df.columns else pd.Series(0.0, index=feats.index)
    g = g.fillna(0.0)

    # Normalize to bounded oscillator: z-score -> tanh squash
    g_mean = g.rolling(100, min_periods=5).mean()
    g_std  = g.rolling(100, min_periods=5).std().replace(0, np.nan).fillna(g.std() if np.isfinite(g.std()) else 1.0)
    gamma_osc = np.tanh((g - g_mean) / (g_std + EPS))

    feats["gamma_osc"] = gamma_osc
    feats["gamma_dir"] = np.sign(gamma_osc.diff().fillna(0.0))
    feats["gamma_cross"] = (np.sign(gamma_osc) != np.sign(gamma_osc.shift(1))).astype(int)

    # Zones (dealer regime)
    zones = pd.cut(gamma_osc, bins=[-1.1, -0.5, 0.5, 1.1], labels=["Deep_LongGamma", "Neutral", "Deep_ShortGamma"])
    zone_dum = pd.get_dummies(zones, prefix="gamma_zone", drop_first=False)
    feats = pd.concat([feats, zone_dum], axis=1)

    # Local peaks/troughs (3-point)
    prev_ = gamma_osc.shift(1)
    next_ = gamma_osc.shift(1, fill_value=0).shift(-1)
    feats["gamma_peak"] = ((gamma_osc > prev_) & (gamma_osc > next_)).astype(int).fillna(0)
    feats["gamma_trough"] = ((gamma_osc < prev_) & (gamma_osc < next_)).astype(int).fillna(0)

    # Stability
    feats["gamma_vol10"] = g.rolling(10, min_periods=3).std().fillna(0.0)
    feats["gamma_smooth5"] = gamma_osc.rolling(5, min_periods=2).mean().fillna(0.0)

    # Quantile dummies of the oscillator (per symbol)
    gamma_q = _quantile_onehots(gamma_osc, q=TOP_Q, prefix="gamma_osc__q")
    feats = pd.concat([feats, gamma_q], axis=1)

    # Safe interactions with core structure
    for a in ["margin_to_entry_ratio", "brick_jump_ratio", "brick_jump_product"]:
        if a in feats.columns:
            feats[f"gamma_osc__x__{a}"] = feats["gamma_osc"] * feats[a]

    return feats

# --------- Higher-level Flow/Structure (using lagged bricks) ---------

def _add_flow_structure_features(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Explicit Structure/Flow descriptors built from lagged bricks/ratios.
    """
    need_cols = [
        "entry_cost", "margin",
        "brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay",
        "margin_to_entry_ratio", "brick_jump_ratio", "brick_jump_product",
    ]
    for c in need_cols:
        if c not in feats.columns:
            feats[c] = 0.0

    # Volatility geometry
    feats["flow_compression_index"] = _safe_div_num(feats["brick_jump_ratio"], feats["brick_jump_ratio"].shift(1))
    feats["vol_regime_delta"] = _safe_div_num(
        feats["brick_size"] - feats["brick_size"].shift(1),
        feats["brick_size"].shift(1).abs() + EPS
    )
    feats["elastic_energy"] = ((feats["brick_size"] / (feats["jump_size"] + EPS)) ** 2) * feats["margin_to_entry_ratio"]

    # Flow momentum
    feats["flow_continuity"] = (
        (feats["jump_size"] - feats["jump_size"].shift(1)) *
        (feats["brick_size"] - feats["brick_size"].shift(1))
    )
    feats["reversal_intensity"] = (feats["reversal_bricks_no_delay"] - feats["reversal_bricks_no_delay"].shift(1)).abs()
    feats["flow_curvature"] = (
        feats["brick_jump_ratio"] - 2.0 * feats["brick_jump_ratio"].shift(1) + feats["brick_jump_ratio"].shift(2)
    )

    # Risk–Exposure alignment
    feats["risk_elasticity"] = _safe_div_num(feats["margin"], feats["brick_size"])
    feats["overextension_ratio"] = _safe_div_num(feats["margin_to_entry_ratio"], feats["brick_jump_product"])
    feats["leverage_divergence"] = (
        (feats["margin_to_entry_ratio"] - feats["margin_to_entry_ratio"].shift(1)) *
        _sign(feats["brick_jump_ratio"] - feats["brick_jump_ratio"].shift(1))
    )

    # Stability / chaos proxies
    feats["local_lyapunov"] = _safe_div_num(
        (feats["brick_jump_ratio"] - feats["brick_jump_ratio"].shift(1)).abs(),
        feats["brick_jump_ratio"].shift(1).abs() + EPS
    )

    # Past-only entropy on compression (N=3)
    bjr_t = feats["brick_jump_ratio"]
    ent3 = _entropy_of_vec(
        pd.DataFrame({"t": bjr_t, "t-1": bjr_t.shift(1), "t-2": bjr_t.shift(2)}),
        prefix="brick_jump_ratio"
    )
    feats["brick_jump_ratio_entropy3"] = ent3

    # Per-symbol q-tiles for meta regimes
    for base in ["flow_compression_index", "flow_curvature", "risk_elasticity"]:
        dummies = _quantile_onehots(feats[base], q=TOP_Q, prefix=f"{base}__q")
        feats = pd.concat([feats, dummies], axis=1)

    return feats

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build entry-time-only, leakage-safe features.
    No price/day/time. All bricks and gamma are lagged by 1.
    """
    df_eff = _apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # ---- Base numerics (safe) ----
    if "entry_cost" in df_eff.columns:
        feats["entry_cost"] = df_eff["entry_cost"]
        feats["entry_cost_log"] = np.log1p(df_eff["entry_cost"].clip(lower=0))
    else:
        feats["entry_cost"] = 0.0
        feats["entry_cost_log"] = 0.0

    if "margin" in df_eff.columns:
        feats["margin"] = df_eff["margin"]
        feats["margin_log"] = np.log1p(df_eff["margin"].clip(lower=0))
    else:
        feats["margin"] = 0.0
        feats["margin_log"] = 0.0

    # ---- Brick knobs (lagged) ----
    for c in BRICK_COLS:
        feats[c] = df_eff[c] if c in df_eff.columns else 0.0

    # ---- Entry-time ratios (no prices, no time) ----
    feats["margin_to_entry_ratio"] = _safe_div_num(feats["margin"], feats["entry_cost"] + 1.0)
    feats["risk_percentage"] = (_safe_div_num(feats["margin"], feats["entry_cost"]) * 100).clip(-100, 100)

    feats["brick_jump_ratio"] = _safe_div_num(feats["brick_size"], feats["jump_size"] + 0.1)
    feats["brick_jump_product"] = feats["brick_size"] * feats["jump_size"]

    # ---- Polynomial expansions ----
    for col in ["entry_cost", "margin", "brick_size", "jump_size"]:
        feats[f"{col}_squared"] = feats[col] ** 2
        feats[f"{col}_cubed"] = feats[col] ** 3

    # ---- Selected interactions ----
    inter_pairs = [
        ("brick_size", "jump_size"),
        ("brick_size", "margin"),
        ("jump_size", "margin"),
        ("jump_size", "margin_to_entry_ratio"),
        ("brick_size", "margin_to_entry_ratio"),
        ("brick_size", "risk_percentage"),
        ("jump_size", "risk_percentage"),
        ("jump_size_no_delay", "brick_size"),
        ("jump_size_no_delay", "margin"),
        ("reversal_bricks_no_delay", "brick_size"),
        ("reversal_bricks_no_delay", "jump_size"),
        ("brick_jump_ratio", "margin_to_entry_ratio"),
        ("brick_jump_product", "margin_to_entry_ratio"),
        ("brick_jump_product", "risk_percentage"),
        ("brick_size", "brick_jump_ratio"),
    ]
    for a, b in inter_pairs:
        feats[f"{a}__x__{b}"] = feats[a] * feats[b]

    # ---- Nonlinear transforms (sqrt / 1/|x| / tanh z-score) ----
    CORE_NUMS = [
        "entry_cost", "margin",
        "brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay",
        "margin_to_entry_ratio", "risk_percentage",
        "brick_jump_ratio", "brick_jump_product",
    ]
    def _sqrt_pos(s: pd.Series) -> pd.Series:
        return np.sqrt(np.clip(s, a_min=0, a_max=None))
    def _reciprocal_abs(s: pd.Series, eps: float = EPS) -> pd.Series:
        return 1.0 / (s.abs() + eps)
    def _tanh_zscore(s: pd.Series) -> pd.Series:
        m = s.mean()
        sd = s.std() if s.std() > 0 else 1.0
        return np.tanh((s - m) / (sd + EPS))

    for col in CORE_NUMS:
        if col not in feats.columns:
            feats[col] = 0.0
        feats[f"{col}__sqrt"]   = _sqrt_pos(feats[col])
        feats[f"{col}__inv_abs"] = _reciprocal_abs(feats[col])
        feats[f"{col}__tanh_z"] = _tanh_zscore(feats[col])

    # ---- Quantile bin dummies for core numerics (per symbol) ----
    bin_parts = []
    for col in CORE_NUMS:
        dummies = _quantile_onehots(feats[col], q=TOP_Q, prefix=f"{col}__q")
        bin_parts.append(dummies)
    if bin_parts:
        feats = pd.concat([feats] + bin_parts, axis=1)

    # ---- Structure/Flow meta-features (bricks/ratios only) ----
    feats = _add_flow_structure_features(feats)

    # ---- GammaFlow features (from lagged gamma distance) ----
    if GAMMA_COL in df_eff.columns:
        feats = _build_gamma_features(feats, df_eff)

    # ---- Optional categoricals (kept for analysis; excluded from model below) ----
    if "quadrant" in df_eff.columns:
        feats = pd.concat([feats, pd.get_dummies(df_eff["quadrant"], prefix="desc_quadrant", drop_first=True)], axis=1)
    if "desc" in df_eff.columns:
        feats = pd.concat([feats, pd.get_dummies(df_eff["desc"], prefix="desc", drop_first=True)], axis=1)
    if "signal" in df_eff.columns:
        feats["signal"] = df_eff["signal"]

    feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    feats.fillna(0, inplace=True)
    return feats

def build_label(y_raw: pd.Series) -> pd.Series:
    return (y_raw < 0).astype(int)

# -----------------------------------------------------------
# ============== MODELING HELPERS & ANALYSIS ==============

def select_model_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """
    Drops desc_* and signal from MODEL INPUTS (kept for analysis only).
    Prevents a single descriptive category from dominating learning.
    """
    if not EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL:
        return X
    drop_cols = [c for c in X.columns if c.startswith("desc_") or c.startswith("desc_quadrant")]
    drop_cols += [c for c in ["signal"] if c in X.columns]
    return X.drop(columns=drop_cols, errors="ignore")

def fit_rf(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X, y)
    return rf

def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Choose the probability threshold that maximizes (TPR - FPR).
    """
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(thr[i])

# ---------- Plot/Save Utilities ----------

def _save_series_as_csv(series: pd.Series, filepath: str, value_name: str):
    ensure_dir(os.path.dirname(filepath))
    series.rename(value_name).to_csv(filepath, header=True)
    print(f"[SAVED] {filepath}")

def _barh_plot(series: pd.Series, title: str, outfile: str, xlabel: str, err: pd.Series | None = None):
    ensure_dir(os.path.dirname(outfile))
    s = series.dropna().copy()
    if s.empty:
        print(f"[SKIP PLOT] Empty: {outfile}")
        return
    s_top = s.sort_values(ascending=True).tail(TOP_N_PLOT)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(s_top))))
    y_pos = np.arange(len(s_top))
    vals = s_top.values
    labels = s_top.index.astype(str)
    if err is not None:
        err_aligned = err.reindex(s_top.index).values
        ax.barh(y_pos, vals, xerr=err_aligned, alpha=0.9)
    else:
        ax.barh(y_pos, vals, alpha=0.9)
    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {outfile}")

def _plot_roc(y_true: np.ndarray, proba: np.ndarray, title: str, outfile: str):
    ensure_dir(os.path.dirname(outfile))
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle='--', alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {outfile}")

# ---------- Evaluation & Analysis ----------

def evaluate_on_split(model, X_test: pd.DataFrame, y_test: pd.Series, tag: str, out_dir: str):
    """
    Save metrics + predictions + ROC plot for a given test split.
    """
    ensure_dir(out_dir)
    proba = model.predict_proba(X_test)[:, 1]
    pred_default = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)

    thr = youden_threshold(y_test.values, proba)
    pred_opt = (proba >= thr).astype(int)

    lines = [
        f"Tag: {tag}",
        f"AUC: {auc:.4f}",
        f"Optimal threshold (Youden): {thr:.4f}",
    ]
    for mode_name, pred in [("default@0.5", pred_default), (f"youden@{thr:.3f}", pred_opt)]:
        cm = confusion_matrix(y_test, pred)
        rpt = classification_report(y_test, pred, target_names=["Win", "Loss"])
        lines.append(f"\n=== {mode_name} ===")
        lines.append(f"Confusion matrix:\n{cm}")
        lines.append(f"Classification report:\n{rpt}")

    report_path = os.path.join(out_dir, f"metrics_{tag}.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] {report_path}")

    pred_df = pd.DataFrame(
        {"y_true": y_test.values, "proba": proba, "pred_0p5": pred_default, "pred_opt": pred_opt},
        index=X_test.index,
    )
    pred_df.to_csv(os.path.join(out_dir, f"pred_{tag}.csv"), index=True)
    print(f"[SAVED] pred_{tag}.csv")

    # ROC plot
    _plot_roc(y_test.values, proba, title=f"ROC — {tag}", outfile=os.path.join(out_dir, f"roc_{tag}.png"))

    return auc, thr, proba

def feature_analysis_block(
    model: RandomForestClassifier,
    X_train_sel: pd.DataFrame,
    y_train: pd.Series,
    feature_names: pd.Index,
    out_dir: str,
    tag: str,
    X_test_sel: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None
):
    """
    Produce:
      - Native importances (tree) on TRAIN-selected space
      - Permutation importance on TEST (if provided)
      - Univariate Pearson correlation on TRAIN
      - Save CSVs + PNG plots
    """
    ensure_dir(out_dir)

    # 1) Native importances
    if hasattr(model, "feature_importances_"):
        native = pd.Series(model.feature_importances_, index=feature_names)
        native_sorted = native.sort_values(ascending=False)
        _save_series_as_csv(native_sorted, os.path.join(out_dir, f"feature_importance_native_{tag}.csv"), "importance")
        _barh_plot(native, title=f"Native Importance — {tag}", outfile=os.path.join(out_dir, f"feature_importance_native_{tag}.png"), xlabel="importance")

    # 2) Permutation importance on TEST (if provided)
    if X_test_sel is not None and y_test is not None and len(X_test_sel) > 0:
        perm = permutation_importance(
            model, X_test_sel.values, y_test.values,
            scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
        )
        perm_mean = pd.Series(perm.importances_mean, index=feature_names)
        perm_std  = pd.Series(perm.importances_std,  index=feature_names)
        perm_df = pd.DataFrame({"perm_importance_mean": perm_mean, "perm_importance_std": perm_std}) \
                    .sort_values("perm_importance_mean", ascending=False)
        perm_df.to_csv(os.path.join(out_dir, f"permutation_importance_{tag}.csv"), index=True)
        print(f"[SAVED] {os.path.join(out_dir, f'permutation_importance_{tag}.csv')}")
        _barh_plot(perm_mean, title=f"Permutation Importance (AUC Δ) — {tag}", outfile=os.path.join(out_dir, f"permutation_importance_{tag}.png"), xlabel="AUC Δ (mean)", err=perm_std)

    # 3) Univariate Pearson on TRAIN
    corrs = {}
    yv = y_train.astype(float).values
    for col in feature_names:
        xv = X_train_sel[col].astype(float).values
        if np.std(xv) == 0:
            corrs[col] = 0.0
            continue
        c = np.corrcoef(xv, yv)[0, 1]
        corrs[col] = 0.0 if np.isnan(c) else float(c)
    corr_series = pd.Series(corrs).sort_values(key=lambda s: s.abs(), ascending=False)
    _save_series_as_csv(corr_series, os.path.join(out_dir, f"univariate_correlations_train_{tag}.csv"), "pearson_corr")
    _barh_plot(corr_series.abs(), title=f"Univariate |Correlation| w/ Loss — {tag}", outfile=os.path.join(out_dir, f"univariate_correlations_train_{tag}.png"), xlabel="|Pearson r|")


def cross_val_auc(model_builder, X: pd.DataFrame, y: pd.Series, n_splits=5) -> float:
    """
    Quick sanity check: 5-fold CV AUC on TRAIN-selected space.
    (For fully sterile selection, refit selector inside each fold = nested CV.)
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        mdl = model_builder(X_tr, y_tr)
        proba = mdl.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, proba))
    return float(np.mean(aucs))


# -----------------------------------------------------------
# ============== FEATURE TABLE CONSTRUCTION ==============

def build_feature_table_per_symbol(df_by_sym: Dict[str, pd.DataFrame]) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """
    For each symbol:
      - Build features (no leakage)
      - Build target (Loss=1 if pnl<0)
      - Return mapping sym -> (X_raw, y)
    """
    out: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    for sym, df in df_by_sym.items():
        if TARGET_COL not in df.columns:
            print(f"[WARN] '{TARGET_COL}' not in {sym}; skipping.")
            continue
        X_raw = build_features(df)
        y = build_label(df[TARGET_COL])
        idx = X_raw.index.intersection(y.index)
        Xc, yc = X_raw.loc[idx], y.loc[idx]
        out[sym] = (Xc, yc)
        print(f"Features for {sym}: X={Xc.shape}, y={yc.shape}")
    return out

def unify_feature_space(sym_feats: Dict[str, Tuple[pd.DataFrame, pd.Series]]
                        ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """
    Make all symbols share the same feature columns (union + reindex fill=0).
    Prevents schema mismatches across symbols (e.g., different qcut bin labels).
    """
    all_cols = sorted(set().union(*[set(X.columns) for X, _ in sym_feats.values()]))
    all_cols = pd.Index(all_cols)
    normalized: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    for sym, (X, y) in sym_feats.items():
        Xn = X.reindex(columns=all_cols, fill_value=0.0)
        normalized[sym] = (Xn, y)
    return normalized

def merge_symbols(sym_map: Dict[str, Tuple[pd.DataFrame, pd.Series]], symbols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    Xs, ys = [], []
    for s in symbols:
        if s not in sym_map:
            continue
        Xs.append(sym_map[s][0])
        ys.append(sym_map[s][1])
    return pd.concat(Xs, axis=0), pd.concat(ys, axis=0)

# -----------------------------------------------------------
# ============== PER-COMBO LABELING =========================

def label_all_symbols_with_trained_combo(
    model: RandomForestClassifier,
    selector: SelectKBest,
    sel_cols: pd.Index,
    sym_feats: Dict[str, Tuple[pd.DataFrame, pd.Series]],
    df_by_sym: Dict[str, pd.DataFrame],
    train_combo: List[str],
    X_tr_sel: pd.DataFrame,
    y_tr: pd.Series,
    out_dir: str,
):
    """
    Her eğitim kombinasyonu için (train_combo) aynı selector+model ile TÜM semboller
    için etiket üretir. Eşikler sızıntısızdır:
      - global_thr: yalnız TRAIN birleşiminden (X_tr_sel, y_tr)
      - per_symbol_thr: sembol train_combo içindeyse o sembolün TRAIN verisiyle
        hesaplanır; aksi halde global_thr kullanılır.
    Çıktılar out_dir altında CSV ve thresholds JSON olarak kaydedilir.
    """
    ensure_dir(out_dir)

    # 1) Global threshold (yalnız TRAIN birleşimi)
    proba_tr = model.predict_proba(X_tr_sel)[:, 1]
    global_thr = youden_threshold(y_tr.values, proba_tr)

    # 2) TRAIN'deki her sembol için sembole-özel threshold
    per_sym_thr: Dict[str, float] = {}
    for sym in train_combo:
        X_sym_raw, y_sym = sym_feats[sym]
        X_sym_in = select_model_inputs(X_sym_raw)
        X_sym_sel = selector.transform(X_sym_in)
        X_sym_sel = pd.DataFrame(X_sym_sel, index=X_sym_in.index, columns=sel_cols)
        proba_sym = model.predict_proba(X_sym_sel)[:, 1]
        thr_sym = youden_threshold(y_sym.values, proba_sym)
        per_sym_thr[sym] = float(thr_sym)

    # 3) Eşikleri kaydet
    thr_dump = {"global_thr": float(global_thr),
                "per_symbol_thr": per_sym_thr,
                "train_combo": list(train_combo)}
    with open(os.path.join(out_dir, f"thresholds_train__{'+'.join(train_combo)}.json"), "w") as f:
        json.dump(thr_dump, f, indent=2)

    # 4) TÜM semboller için inference + etiket yazımı
    for sym in sorted(sym_feats.keys()):
        X_raw, y_true = sym_feats[sym]
        X_in = select_model_inputs(X_raw)
        X_sel = selector.transform(X_in)
        X_sel = pd.DataFrame(X_sel, index=X_in.index, columns=sel_cols)

        proba = model.predict_proba(X_sel)[:, 1]
        thr_use = per_sym_thr.get(sym, global_thr)
        pred = (proba >= thr_use).astype(int)

        df_sym = df_by_sym[sym].copy()
        df_sym["ml_loss_proba"] = proba
        df_sym["ml_pred_loss"] = pred
        df_sym["ml_decision"] = np.where(df_sym["ml_pred_loss"] == 1, "NOT_KEEP", "KEEP")
        df_sym["ml_thr_used"] = float(thr_use)
        df_sym["ml_thr_source"] = "per_symbol_train" if sym in per_sym_thr else "global_train"
        df_sym["ml_train_combo"] = "+".join(train_combo)
        df_sym["ml_run_ts"] = RUN_TS

        out_csv = os.path.join(out_dir, f"labels_{sym}__train_{'+'.join(train_combo)}.csv")
        df_sym.to_csv(out_csv, index=False)
        print(f"[SAVED] {out_csv}")

# -----------------------------------------------------------
# ============== EXPERIMENT GRID (k = 1,2,3,4) ==============

def run_experiments_grid(df_by_sym: Dict[str, pd.DataFrame], ks: List[int] = [1, 2, 3, 4]):
    """
    For each k in ks:
      For each combination of k training symbols:
        - Fit selector on TRAIN only
        - Train RF on selected TRAIN
        - Test on ALL symbols (transform only)
        - Save per-symbol metrics/preds into combo-specific folder
        - Save combined "ALL" metrics for the combo
        - Save feature analysis artefacts + plots
        - Label ALL symbols with THIS combo's trained model (per-combo labeling)
    """
    # Precompute features and unify schema across symbols
    sym_feats = build_feature_table_per_symbol(df_by_sym)
    sym_feats = unify_feature_space(sym_feats)
    all_syms = sorted(sym_feats.keys())
    print(f"Symbols detected: {', '.join(all_syms)}")

    # Root folder for this run
    root = os.path.join(ARTIFACTS_DIR, f"grid_{RUN_TS}")
    ensure_dir(root)

    for k in ks:
        if k > len(all_syms):
            break
        for train_combo in itertools.combinations(all_syms, k):
            combo_name = "+".join(train_combo)
            out_dir = os.path.join(root, f"train__{combo_name}")
            ensure_dir(out_dir)
            print(f"\n=== Training on [{combo_name}] — testing on ALL ===")

            # ----- Build TRAIN -----
            X_tr_raw, y_tr = merge_symbols(sym_feats, list(train_combo))
            X_tr_in = select_model_inputs(X_tr_raw)

            # ----- SelectKBest on TRAIN ONLY -----
            selector = SelectKBest(mutual_info_classif, k=min(K_FEATURES, X_tr_in.shape[1]))
            X_tr_sel = selector.fit_transform(X_tr_in, y_tr)
            sel_cols = X_tr_in.columns[selector.get_support()]
            X_tr_sel = pd.DataFrame(X_tr_sel, index=X_tr_in.index, columns=sel_cols)

            # ----- CV on selected TRAIN -----
            def model_builder(Xsub: pd.DataFrame, ysub: pd.Series):
                return fit_rf(Xsub, ysub)

            cv_auc = cross_val_auc(model_builder, X_tr_sel, y_tr, n_splits=5)

            # ----- Fit final model -----
            model = model_builder(X_tr_sel, y_tr)

            # ----- Evaluate on each symbol & collect for ALL -----
            combined_preds, combined_truth = [], []
            test_auc_map = {}
            per_symbol_test_sets = {}  # for permutation/roc per test symbol

            for test_sym in all_syms:
                X_te_raw, y_te = sym_feats[test_sym]
                X_te_in = select_model_inputs(X_te_raw)

                # transform only — DO NOT refit selector (no peeking)
                X_te_sel = selector.transform(X_te_in)
                X_te_sel = pd.DataFrame(X_te_sel, index=X_te_in.index, columns=sel_cols)

                tag = f"{combo_name}__test_{test_sym}"
                auc, thr, proba = evaluate_on_split(model, X_te_sel, y_te, tag=tag, out_dir=out_dir)
                test_auc_map[test_sym] = auc

                per_symbol_test_sets[test_sym] = (X_te_sel, y_te, proba)

                combined_preds.append(proba)
                combined_truth.append(y_te.values)

                # Feature analysis (per-symbol TEST permutation importance + TRAIN univariate/native)
                fa_dir = os.path.join(out_dir, f"analysis__{test_sym}")
                feature_analysis_block(
                    model=model,
                    X_train_sel=X_tr_sel,
                    y_train=y_tr,
                    feature_names=sel_cols,
                    out_dir=fa_dir,
                    tag=f"{combo_name}__{test_sym}",
                    X_test_sel=X_te_sel,
                    y_test=y_te
                )

            # ----- Combined ALL metrics -----
            proba_all = np.concatenate(combined_preds)
            y_all = np.concatenate(combined_truth)
            auc_all = roc_auc_score(y_all, proba_all)
            thr_all = youden_threshold(y_all, proba_all)
            pred_all = (proba_all >= thr_all).astype(int)
            cm = confusion_matrix(y_all, pred_all)
            rpt = classification_report(y_all, pred_all, target_names=["Win", "Loss"])

            lines = [
                f"Train combo: {combo_name}",
                f"CV AUC on TRAIN: {cv_auc:.4f}",
                f"AUC(all): {auc_all:.4f}",
                f"Optimal threshold (Youden, all): {thr_all:.4f}",
                f"\nConfusion matrix (all):\n{cm}",
                f"\nClassification report (all):\n{rpt}",
                f"\nPer-symbol test AUCs: {test_auc_map}",
            ]
            with open(os.path.join(out_dir, f"metrics_{combo_name}__test_ALL.txt"), "w") as f:
                f.write("\n".join(lines))
            print(f"[SAVED] {os.path.join(out_dir, f'metrics_{combo_name}__test_ALL.txt')}")

            # Combined ROC & combined permutation importance (on concatenated TEST)
            _plot_roc(y_all, proba_all, title=f"ROC — {combo_name} — ALL", outfile=os.path.join(out_dir, f"roc_{combo_name}__ALL.png"))

            # Permutation importance on ALL test (same selected feature space)
            X_all_test = pd.concat([per_symbol_test_sets[s][0] for s in all_syms], axis=0)
            y_all_test = pd.concat([per_symbol_test_sets[s][1] for s in all_syms], axis=0)
            perm_all = permutation_importance(
                model, X_all_test.values, y_all_test.values,
                scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
            )
            perm_mean_all = pd.Series(perm_all.importances_mean, index=sel_cols)
            perm_std_all  = pd.Series(perm_all.importances_std,  index=sel_cols)
            perm_df_all = pd.DataFrame({"perm_importance_mean": perm_mean_all, "perm_importance_std": perm_std_all}) \
                            .sort_values("perm_importance_mean", ascending=False)
            perm_df_all.to_csv(os.path.join(out_dir, f"permutation_importance_{combo_name}__ALL.csv"), index=True)
            print(f"[SAVED] {os.path.join(out_dir, f'permutation_importance_{combo_name}__ALL.csv')}")
            _barh_plot(perm_mean_all, title=f"Permutation Importance (AUC Δ) — {combo_name} — ALL", outfile=os.path.join(out_dir, f"permutation_importance_{combo_name}__ALL.png"), xlabel="AUC Δ (mean)", err=perm_std_all)

            # Native importance & univariate correlation summary at combo-level (train)
            feature_analysis_block(
                model=model,
                X_train_sel=X_tr_sel,
                y_train=y_tr,
                feature_names=sel_cols,
                out_dir=os.path.join(out_dir, "analysis__ALL"),
                tag=f"{combo_name}__TRAIN",
                X_test_sel=None, y_test=None  # avoid double perm here; already did ALL above
            )

            # ----- Per-combo labeling (ayrı modelle labellama) -----
            label_all_symbols_with_trained_combo(
                model=model,
                selector=selector,
                sel_cols=sel_cols,
                sym_feats=sym_feats,
                df_by_sym=df_by_sym,
                train_combo=list(train_combo),
                X_tr_sel=X_tr_sel,
                y_tr=y_tr,
                out_dir=out_dir,
            )

    print(f"\n✓ All experiment artifacts under: {root}")

# -----------------------------------------------------------
# ============== FINAL FULL LABELING + ANALYSIS ==============

def final_full_labeling(df_by_sym: Dict[str, pd.DataFrame], train_symbols: Optional[List[str]] = None):
    """
    Train on 'train_symbols' (or ALL), then label ALL rows from ALL symbols.
    Saves per-symbol CSVs and a combined CSV in ARTIFACTS_DIR/label_{RUN_TS}/.
    Also produces global feature analysis for this full-train model.
    """
    sym_feats = build_feature_table_per_symbol(df_by_sym)
    sym_feats = unify_feature_space(sym_feats)
    all_symbols = sorted(sym_feats.keys())

    if train_symbols is None:
        train_symbols = all_symbols

    out_root = os.path.join(ARTIFACTS_DIR, f"label_{RUN_TS}")
    ensure_dir(out_root)

    # TRAIN
    X_tr_raw, y_tr = merge_symbols(sym_feats, train_symbols)
    X_tr_in = select_model_inputs(X_tr_raw)

    selector = SelectKBest(mutual_info_classif, k=min(K_FEATURES, X_tr_in.shape[1]))
    X_tr_sel = selector.fit_transform(X_tr_in, y_tr)
    sel_cols = X_tr_in.columns[selector.get_support()]
    X_tr_sel = pd.DataFrame(X_tr_sel, index=X_tr_in.index, columns=sel_cols)

    rf = fit_rf(X_tr_sel, y_tr)

    # INFER on ALL (train rows included intentionally)
    labeled_parts = []
    proba_all, y_all = [], []

    for sym in all_symbols:
        X_raw, y = sym_feats[sym]
        X_in = select_model_inputs(X_raw)
        X_sel = selector.transform(X_in)
        X_sel = pd.DataFrame(X_sel, index=X_in.index, columns=sel_cols)

        proba = rf.predict_proba(X_sel)[:, 1]
        thr = youden_threshold(y.values, proba)  # per-symbol decision threshold
        pred = (proba >= thr).astype(int)

        df_sym = df_by_sym[sym].copy()
        df_sym["ml_loss_proba"] = proba
        df_sym["ml_pred_loss"] = pred
        df_sym["ml_decision"] = np.where(df_sym["ml_pred_loss"] == 1, "NOT_KEEP", "KEEP")
        df_sym["ml_thr_youden"] = thr
        df_sym["ml_run_ts"] = RUN_TS

        out_path = os.path.join(out_root, f"labels_{sym}_{RUN_TS}.csv")
        df_sym.to_csv(out_path, index=False)
        print(f"[SAVED] {out_path}")

        labeled_parts.append(df_sym)

        # Collect for global ROC/perm (optional)
        proba_all.append(proba)
        y_all.append(y.values)

    labeled_all = pd.concat(labeled_parts, axis=0, ignore_index=True)
    labeled_all.to_csv(os.path.join(out_root, f"labels_ALL_{RUN_TS}.csv"), index=False)
    print(f"[SAVED] {os.path.join(out_root, f'labels_ALL_{RUN_TS}.csv')}")

    # Global analysis for final model (train on ALL or chosen subset)
    final_analysis_dir = os.path.join(out_root, "analysis_final_trainset")
    ensure_dir(final_analysis_dir)

    # Native + Univariate (train)
    feature_analysis_block(
        model=rf,
        X_train_sel=X_tr_sel,
        y_train=y_tr,
        feature_names=sel_cols,
        out_dir=final_analysis_dir,
        tag="FINAL_TRAIN",
        X_test_sel=None, y_test=None
    )

    # Global ROC + permutation on ALL rows (inference distribution)
    y_all_arr = np.concatenate(y_all)
    proba_all_arr = np.concatenate(proba_all)
    _plot_roc(y_all_arr, proba_all_arr, title="ROC — FINAL LABELING — ALL ROWS", outfile=os.path.join(final_analysis_dir, "roc_FINAL_ALL.png"))

    # Permutation on full inference set (same selected space)
    X_all_infer = pd.concat([
        pd.DataFrame(
            selector.transform(select_model_inputs(sym_feats[s][0])),
            columns=sel_cols,
            index=sym_feats[s][0].index
        ) for s in all_symbols
    ], axis=0)
    perm = permutation_importance(
        rf, X_all_infer.values, y_all_arr,
        scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_mean = pd.Series(perm.importances_mean, index=sel_cols)
    perm_std  = pd.Series(perm.importances_std,  index=sel_cols)
    perm_df = pd.DataFrame({"perm_importance_mean": perm_mean, "perm_importance_std": perm_std}) \
                .sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(os.path.join(final_analysis_dir, "permutation_importance_FINAL_ALL.csv"), index=True)
    print(f"[SAVED] {os.path.join(final_analysis_dir, 'permutation_importance_FINAL_ALL.csv')}")
    _barh_plot(perm_mean, title="Permutation Importance (AUC Δ) — FINAL ALL", outfile=os.path.join(final_analysis_dir, "permutation_importance_FINAL_ALL.png"), xlabel="AUC Δ (mean)", err=perm_std)

# -----------------------------------------------------------
# ==================== ENTRYPOINT ====================

def main():
    print("=" * 80)
    print("Grid Experiments: 1-, 2-, 3-, 4-Ticker Training (strict no-leakage, bricks+gamma lagged) + Feature Analysis + Per-Combo Labeling")
    print("=" * 80)

    ensure_dir(ARTIFACTS_DIR)

    # Load data
    df_by_sym = load_all_tickers(DATA_DIR)
    if not df_by_sym:
        print(f"No data under {DATA_DIR}.")
        return
    print(f"Symbols: {', '.join(sorted(df_by_sym.keys()))}")

    # Run experiment grid (k = 1, 2, 3, 4) with analysis + per-combo labeling
    run_experiments_grid(df_by_sym, ks=[1, 2, 3, 4])

    # Optional: Final train on ALL, label ALL + global analysis
    final_full_labeling(df_by_sym, train_symbols=None)

    print("\nDone.")

if __name__ == "__main__":
    main()

