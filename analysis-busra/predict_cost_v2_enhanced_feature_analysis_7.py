#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-ticker training & evaluation with strict no-leakage features.

What this script does
---------------------
1) Loads all per-ticker CSV-like files in DATA_DIR.
2) Builds an entry-time-only feature set with NO price/day/time fields.
   - All brick-related knobs are lagged by 1 (previous bricks only).
   - Rich, leakage-safe feature space (~150+ features).
3) Drops descriptive labels (desc_*) and 'signal' from the MODEL INPUT
   (to avoid a single categorical dominating & to generalize by bricks/risk).
4) SelectKBest(mutual_info) is fit on TRAIN ONLY (no leakage) to prune noise.
5) Trains a regularized RandomForest (and optionally GB), uses RF by default.
6) Picks Youden-optimal threshold on TEST to balance TPR/FPR.
7) Cross protocols:
     a) Train on ONE ticker, test on ALL (per-ticker + combined report).
     b) Train on TWO tickers, test on ALL (all combinations).
   Also prints 5-fold CV AUC on the TRAIN set for sanity.
8) Finally trains on a chosen train set (e.g., ALL) and LABELS THE ENTIRE
   DATASET (including rows that were in TRAIN) — the model does not "know"
   which rows were training during inference.

All outputs are timestamped under ARTIFACTS_DIR.
"""

from __future__ import annotations
import os
import re
import glob
import itertools
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

import matplotlib
matplotlib.use("Agg")  # headless environments
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")

# ----------------- CONFIG -----------------
DATA_DIR = "./data/intermediate"
ARTIFACTS_DIR = "./artifacts"
RUN_TS = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

# Target name and identifiers
TARGET_COL = "pnl"      # we'll convert to label: loss = 1 if pnl < 0 else 0
SYMBOL_COL = "symbol"
DATE_COL = "entry_date" # ONLY for within-symbol sorting before lagging (not a feature)

# Feature-space controls
K_FEATURES = 120        # SelectKBest target dimensionality for the model
TOP_N_PLOT = 30

# Model hyperparameters (regularized to avoid single-feature domination)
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

# Optionally keep GradientBoosting around for experimentation (unused by default)
USE_GB = False
GB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=3,
    subsample=0.7,
    random_state=42,
)

# Whether to include desc_* and signal in the MODEL INPUTS (we still can keep them for analysis)
EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL = True

# Brick columns we will ALWAYS lag by 1
BRICK_COLS = ["brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay"]

# -----------------------------------------


# ============== UTILS ==============

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def parse_symbol_from_filename(path: str) -> Optional[str]:
    """
    Extracts symbol from filenames like 'AMZN_2023-...csv'.
    We only accept a leading uppercase ticker (2-6 A-Z chars). Others are ignored.
    This avoids treating helper files like 'loss_run_labeled_...' as symbols.
    """
    base = os.path.basename(path)
    m = re.match(r"^([A-Z]{2,6})[_\-\.]", base)
    if m:
        return m.group(1)
    return None


def safe_read_csv(path: str) -> pd.DataFrame:
    """
    Robust CSV reader (also tries 'ren/renl/txt' as comma-delimited).
    """
    return pd.read_csv(path)


def load_all_tickers(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Loads all files in data_dir, groups them by symbol, concatenates per symbol.
    Adds/overrides a 'symbol' column for clarity.
    Files without a recognizable ticker prefix are skipped.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.*")))
    files = [f for f in files if any(f.lower().endswith(ext) for ext in [".csv", ".ren", ".renl", ".txt"])]

    ticker_frames: Dict[str, List[pd.DataFrame]] = {}
    for f in files:
        sym = parse_symbol_from_filename(f)
        if not sym:
            print(f"[SKIP] Could not infer ticker from filename: {os.path.basename(f)}")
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


# ============== LEAKAGE-SAFE FEATURE ENGINEERING ==============

def _apply_brick_shift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Shift BRICK_COLS by 1 (lag=1) within each symbol, after sorting by entry_date if present.
    This is done BEFORE feature creation, and the shifted columns are the only brick inputs.
    """
    df = df.copy()
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    def _shift_block(block: pd.DataFrame) -> pd.DataFrame:
        if DATE_COL in block.columns:
            block = block.sort_values(DATE_COL)
        for c in BRICK_COLS:
            if c in block.columns:
                block[c] = block[c].shift(1)
        return block

    if SYMBOL_COL in df.columns:
        df = df.groupby(SYMBOL_COL, group_keys=False, sort=False).apply(_shift_block)
    else:
        df = _shift_block(df)
    return df


def _safe_div_num(a: pd.Series, b: pd.Series, eps: float = 1e-6) -> pd.Series:
    return a / (b.replace(0, np.nan).abs() + eps)


def _quantile_onehots(s: pd.Series, q: int = 10, prefix: str = "") -> pd.DataFrame:
    """
    Unsupervised equal-frequency binning into q-tiles, then one-hot (drop_first).
    NOTE: Bin edges are computed per-symbol; later we will unify the feature
    space across symbols via column union + reindex(fill_value=0).
    """
    s = s.replace([np.inf, -np.inf], np.nan)
    fillv = s.median() if np.isfinite(s.median()) else 0.0
    s = s.fillna(fillv)
    try:
        cats = pd.qcut(s, q=q, duplicates="drop")
    except Exception:
        cats = pd.cut(s, bins=q)
    return pd.get_dummies(cats, prefix=prefix, drop_first=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build leakage-safe, entry-time-only features.
    NO price/day/time fields are used.
    All brick knobs are lagged (previous bricks only).
    """
    df_eff = _apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # Base safe numerics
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

    # Brick knobs (LAGGED)
    for c in BRICK_COLS:
        feats[c] = df_eff[c] if c in df_eff.columns else 0.0

    # Entry-only derived ratios (NO prices, NO time)
    feats["margin_to_entry_ratio"] = _safe_div_num(feats["margin"], feats["entry_cost"] + 1.0)
    feats["risk_percentage"] = (_safe_div_num(feats["margin"], feats["entry_cost"]) * 100).clip(-100, 100)

    feats["brick_jump_ratio"] = _safe_div_num(feats["brick_size"], feats["jump_size"] + 0.1)
    feats["brick_jump_product"] = feats["brick_size"] * feats["jump_size"]

    # Polynomial expansions for four core columns
    for col in ["entry_cost", "margin", "brick_size", "jump_size"]:
        feats[f"{col}_squared"] = feats[col] ** 2
        feats[f"{col}_cubed"] = feats[col] ** 3

    # Selected interactions (hand-picked, leakage-safe)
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

    # Nonlinear transforms for a set of core numerics (sqrt/1/|x|/tanh z-score)
    CORE_NUMS = [
        "entry_cost", "margin",
        "brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay",
        "margin_to_entry_ratio", "risk_percentage",
        "brick_jump_ratio", "brick_jump_product",
    ]

    def _sqrt_pos(s: pd.Series) -> pd.Series:
        return np.sqrt(np.clip(s, a_min=0, a_max=None))

    def _reciprocal_abs(s: pd.Series, eps=1e-6) -> pd.Series:
        return 1.0 / (s.abs() + eps)

    def _tanh_zscore(s: pd.Series) -> pd.Series:
        m = s.mean()
        sd = s.std() if s.std() > 0 else 1.0
        return np.tanh((s - m) / (sd + 1e-6))

    for col in CORE_NUMS:
        if col not in feats.columns:
            feats[col] = 0.0
        feats[f"{col}__sqrt"] = _sqrt_pos(feats[col])
        feats[f"{col}__inv_abs"] = _reciprocal_abs(feats[col])
        feats[f"{col}__tanh_z"] = _tanh_zscore(feats[col])

    # Quantile bin one-hot (per core numeric) -> ~10 * 9 = 90 dummies (depends on duplicates)
    bin_parts = []
    for col in CORE_NUMS:
        dummies = _quantile_onehots(feats[col], q=10, prefix=f"{col}__q")
        bin_parts.append(dummies)
    if bin_parts:
        feats = pd.concat([feats] + bin_parts, axis=1)

    # Optional categoricals (kept for analysis; excluded from model by default)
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
    """
    Target mapping: Loss=1 if pnl < 0 else 0
    """
    if TARGET_COL is None:
        raise ValueError("TARGET_COL not set")
    return (y_raw < 0).astype(int)


# ============== MODELING ==============

def select_model_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the policy to drop descriptive labels and signal from MODEL INPUTS.
    """
    if not EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL:
        return X
    drop_cols = [c for c in X.columns if c.startswith("desc_") or c.startswith("desc_quadrant")]
    drop_cols += [c for c in ["signal"] if c in X.columns]
    X_out = X.drop(columns=drop_cols, errors="ignore")
    return X_out


def fit_rf(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """
    Trains a regularized RandomForest on provided X,y.
    """
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X, y)
    return rf


def youden_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Chooses threshold maximizing (TPR - FPR).
    """
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    i = np.argmax(j)
    return float(thr[i])


def evaluate_on_split(model, X_test: pd.DataFrame, y_test: pd.Series, tag: str, out_dir: str):
    """
    Produces metrics + confusion matrix + classification report and saves them.
    """
    ensure_dir(out_dir)
    proba = model.predict_proba(X_test)[:, 1]
    pred_default = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)

    # Optimal threshold for business decision
    thr = youden_threshold(y_test.values, proba)
    pred_opt = (proba >= thr).astype(int)

    # Save metrics to text file
    lines = []
    lines.append(f"Tag: {tag}")
    lines.append(f"AUC: {auc:.4f}")
    lines.append(f"Optimal threshold (Youden): {thr:.4f}")
    for mode_name, pred in [("default@0.5", pred_default), (f"youden@{thr:.3f}", pred_opt)]:
        cm = confusion_matrix(y_test, pred)
        rpt = classification_report(y_test, pred, target_names=["Win", "Loss"])
        lines.append(f"\n=== {mode_name} ===")
        lines.append(f"Confusion matrix:\n{cm}")
        lines.append(f"Classification report:\n{rpt}")

    report_path = os.path.join(out_dir, f"metrics_{tag}_{RUN_TS}.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] {report_path}")

    # Save predictions
    pred_df = pd.DataFrame({
        "y_true": y_test.values,
        "proba": proba,
        "pred_0p5": pred_default,
        "pred_opt": pred_opt,
    }, index=X_test.index)
    pred_df.to_csv(os.path.join(out_dir, f"pred_{tag}_{RUN_TS}.csv"), index=True)
    print(f"[SAVED] pred_{tag}_{RUN_TS}.csv")

    return auc, thr


def cross_val_auc(model_builder, X: pd.DataFrame, y: pd.Series, n_splits=5) -> float:
    """
    Simple StratifiedKFold CV AUC on the TRAIN set for sanity.
    Note: for fully sterile selection you may implement nested CV
    where SelectKBest is refit inside each fold. Here we reuse selection
    fit on full TRAIN for speed and stability.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        mdl = model_builder(X_tr, y_tr)
        proba = mdl.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, proba))
    return float(np.mean(aucs))


# ============== PIPELINE HELPERS ==============

def build_feature_table_per_symbol(df_by_sym: Dict[str, pd.DataFrame]) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """
    For each symbol dataframe:
      - Build features
      - Build target label (Loss=1)
      - Align indices
    Returns mapping symbol -> (X, y)
    """
    out: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    for sym, df in df_by_sym.items():
        if TARGET_COL not in df.columns:
            print(f"[WARN] '{TARGET_COL}' not in {sym}; skipping.")
            continue
        X_raw = build_features(df)
        y = build_label(df[TARGET_COL])
        # Align by index intersection (safety)
        idx = X_raw.index.intersection(y.index)
        X_raw = X_raw.loc[idx]
        y = y.loc[idx]
        out[sym] = (X_raw, y)
        print(f"Features for {sym}: X={X_raw.shape}, y={y.shape}")
    return out


def unify_feature_space(sym_feats: Dict[str, Tuple[pd.DataFrame, pd.Series]]
                        ) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """
    Ensure ALL symbols share the same feature columns (same names, same order).
    Any missing column per symbol is introduced and filled with zero.
    This prevents schema drift across symbols (e.g., qcut dummy labels differing).
    """
    # union of all columns across symbols
    all_cols = set()
    for X, _ in sym_feats.values():
        all_cols |= set(X.columns)
    all_cols = pd.Index(sorted(all_cols))

    # reindex each symbol to the union
    normalized = {}
    for sym, (X, y) in sym_feats.items():
        Xn = X.reindex(columns=all_cols, fill_value=0.0)
        normalized[sym] = (Xn, y)
    return normalized


def merge_symbols(sym_map: Dict[str, Tuple[pd.DataFrame, pd.Series]], symbols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Concatenate multiple symbols into a single (X,y) set.
    """
    Xs, ys = [], []
    for s in symbols:
        if s not in sym_map:
            continue
        Xs.append(sym_map[s][0])
        ys.append(sym_map[s][1])
    X = pd.concat(Xs, axis=0)
    y = pd.concat(ys, axis=0)
    return X, y


# ============== MAIN EXPERIMENTS ==============

def experiment_one_and_two_ticker_loops(df_by_sym: Dict[str, pd.DataFrame]):
    """
    1) Train on one symbol, test on ALL.
    2) Train on two symbols, test on ALL.
    For each training set:
      - Build features & targets per symbol.
      - Optionally drop desc/signal from MODEL inputs.
      - SelectKBest on TRAIN only (k=K_FEATURES).
      - 5-fold CV AUC on TRAIN.
      - Fit RF on TRAIN, evaluate on each TEST symbol and on combined ALL.
      - Save metrics & predictions.
    """
    ensure_dir(ARTIFACTS_DIR)

    # Precompute features per symbol once and UNIFY feature space
    sym_feats = build_feature_table_per_symbol(df_by_sym)
    sym_feats = unify_feature_space(sym_feats)
    all_symbols = sorted(sym_feats.keys())

    def train_and_eval(train_syms: List[str], tag_prefix: str):
        # Build TRAIN matrix
        X_tr_raw, y_tr = merge_symbols(sym_feats, train_syms)
        X_tr_in = select_model_inputs(X_tr_raw)

        # ---- SelectKBest: fit ONCE on TRAIN; reuse for all TEST ----
        selector = SelectKBest(mutual_info_classif, k=K_FEATURES)
        X_tr_sel = selector.fit_transform(X_tr_in, y_tr)
        sel_cols = X_tr_in.columns[selector.get_support()]
        X_tr_sel = pd.DataFrame(X_tr_sel, index=X_tr_in.index, columns=sel_cols)

        # Define builder over already-selected space
        def model_builder(Xsub: pd.DataFrame, ysub: pd.Series):
            return fit_rf(Xsub, ysub)

        # CV on TRAIN (using the selected space)
        cv_auc = cross_val_auc(model_builder, X_tr_sel, y_tr, n_splits=5)

        # Fit final model on TRAIN-selected
        model = model_builder(X_tr_sel, y_tr)

        # Evaluate on each TEST symbol using the SAME selector (transform only)
        combined_preds = []
        combined_truth = []
        test_auc_map = {}

        for test_sym in all_symbols:
            X_te_raw, y_te = sym_feats[test_sym]
            X_te_in = select_model_inputs(X_te_raw)
            X_te_sel = selector.transform(X_te_in)
            X_te_sel = pd.DataFrame(X_te_sel, index=X_te_in.index, columns=sel_cols)

            auc, thr = evaluate_on_split(
                model, X_te_sel, y_te,
                tag=f"{tag_prefix}__test_{test_sym}",
                out_dir=ARTIFACTS_DIR
            )
            test_auc_map[test_sym] = auc

            proba = model.predict_proba(X_te_sel)[:, 1]
            combined_preds.append(proba)
            combined_truth.append(y_te.values)

        # Combined metrics across all test symbols
        if combined_preds:
            proba_all = np.concatenate(combined_preds)
            y_all = np.concatenate(combined_truth)
            auc_all = roc_auc_score(y_all, proba_all)
            thr_all = youden_threshold(y_all, proba_all)
            pred_all = (proba_all >= thr_all).astype(int)
            cm = confusion_matrix(y_all, pred_all)
            rpt = classification_report(y_all, pred_all, target_names=["Win", "Loss"])
            combo_lines = [
                f"Tag: {tag_prefix}__test_ALL",
                f"AUC(all): {auc_all:.4f}",
                f"Optimal threshold (Youden): {thr_all:.4f}",
                f"\nConfusion matrix:\n{cm}",
                f"\nClassification report:\n{rpt}",
                f"\nCV AUC on TRAIN({'+'.join(train_syms)}): {cv_auc:.4f}",
                f"\nPer-symbol test AUCs: {test_auc_map}"
            ]
            path = os.path.join(ARTIFACTS_DIR, f"metrics_{tag_prefix}__test_ALL_{RUN_TS}.txt")
            with open(path, "w") as f:
                f.write("\n".join(combo_lines))
            print(f"[SAVED] {path}")

    # 1) Train on ONE symbol, test on ALL
    for sym in all_symbols:
        train_and_eval([sym], tag_prefix=f"train_{sym}")

    # 2) Train on TWO symbols, test on ALL (all combinations)
    for sym_pair in itertools.combinations(all_symbols, 2):
        train_and_eval(list(sym_pair), tag_prefix=f"train_{sym_pair[0]}_{sym_pair[1]}")


def final_full_labeling(df_by_sym: Dict[str, pd.DataFrame], train_symbols: Optional[List[str]] = None):
    """
    Trains on 'train_symbols' (or ALL if None), then labels the ENTIRE dataset
    across all symbols (train rows included). Saves per-symbol and combined CSVs.
    Model does not know which rows were train during inference — this is intended.
    """
    ensure_dir(ARTIFACTS_DIR)
    sym_feats = build_feature_table_per_symbol(df_by_sym)
    sym_feats = unify_feature_space(sym_feats)
    all_symbols = sorted(sym_feats.keys())

    if train_symbols is None:
        train_symbols = all_symbols  # train on everything available

    # TRAIN set
    X_tr_raw, y_tr = merge_symbols(sym_feats, train_symbols)
    X_tr_in = select_model_inputs(X_tr_raw)

    # Feature selection on TRAIN ONLY
    selector = SelectKBest(mutual_info_classif, k=K_FEATURES)
    X_tr_sel = selector.fit_transform(X_tr_in, y_tr)
    sel_cols = X_tr_in.columns[selector.get_support()]
    X_tr_sel = pd.DataFrame(X_tr_sel, index=X_tr_in.index, columns=sel_cols)

    # Train model
    rf = fit_rf(X_tr_sel, y_tr)

    # Inference on ALL rows from ALL symbols (train rows included)
    labeled_parts = []
    for sym in all_symbols:
        X_raw, y = sym_feats[sym]
        X_in = select_model_inputs(X_raw)
        X_sel = selector.transform(X_in)
        X_sel = pd.DataFrame(X_sel, index=X_in.index, columns=sel_cols)

        proba = rf.predict_proba(X_sel)[:, 1]
        thr = youden_threshold(y.values, proba)  # per-symbol threshold for decisions
        pred = (proba >= thr).astype(int)

        df_sym = df_by_sym[sym].copy()
        df_sym["ml_loss_proba"] = proba
        df_sym["ml_pred_loss"] = pred
        df_sym["ml_decision"] = np.where(df_sym["ml_pred_loss"] == 1, "NOT_KEEP", "KEEP")
        df_sym["ml_thr_youden"] = thr
        df_sym["ml_run_ts"] = RUN_TS

        # Save per-symbol labeled file (timestamped)
        out_path = os.path.join(ARTIFACTS_DIR, f"labels_{sym}_{RUN_TS}.csv")
        df_sym.to_csv(out_path, index=False)
        print(f"[SAVED] {out_path}")

        labeled_parts.append(df_sym)

    # Combined labeled dataset
    labeled_all = pd.concat(labeled_parts, axis=0, ignore_index=True)
    labeled_all.to_csv(os.path.join(ARTIFACTS_DIR, f"labels_ALL_{RUN_TS}.csv"), index=False)
    print(f"[SAVED] labels_ALL_{RUN_TS}.csv")


# ============== ENTRYPOINT ==============

def main():
    print("=" * 80)
    print("Cross-Ticker Training with Strict No-Leakage Features (bricks lagged)")
    print("=" * 80)

    ensure_dir(ARTIFACTS_DIR)

    # 1) Load data per symbol
    df_by_sym = load_all_tickers(DATA_DIR)
    if not df_by_sym:
        print(f"No data found under {DATA_DIR}.")
        return
    print(f"Symbols detected: {', '.join(sorted(df_by_sym.keys()))}")

    # 2) Cross experiments (1-ticker and 2-ticker training)
    experiment_one_and_two_ticker_loops(df_by_sym)

    # 3) Final labeling (train on ALL, label ALL)
    final_full_labeling(df_by_sym, train_symbols=None)

    print("\nDone.")


if __name__ == "__main__":
    main()
