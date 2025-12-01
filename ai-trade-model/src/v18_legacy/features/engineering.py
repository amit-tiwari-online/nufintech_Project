"""
Feature Engineering
===================

This module contains the main feature building pipeline.
All features are entry-time only (no lookahead bias).
"""

import numpy as np
import pandas as pd

from ..config import (
    BRICK_COLS,
    GAMMA_COL,
    TOP_Q,
    EPS,
    TARGET_COL,
    EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL
)
from .transformations import (
    _apply_brick_shift,
    _safe_div_num,
    _quantile_onehots
)
from .gamma_features import _build_gamma_features
from .flow_structure import _add_flow_structure_features


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build entry-time-only, leakage-safe features.

    Pipeline:
    1. Lag all brick columns and gamma by 1 period (prevent lookahead)
    2. Build base numeric features (entry_cost, margin, etc.)
    3. Create ratios and transformations
    4. Add polynomial expansions
    5. Create feature interactions
    6. Add nonlinear transforms (sqrt, reciprocal, tanh z-score)
    7. Create quantile bin dummies
    8. Add structure/flow meta-features
    9. Add gamma flow features
    10. Optional categorical features (for analysis only)

    **NO PRICE/DAY/TIME** - All features derived from brick structure and gamma.

    Args:
        df: Raw DataFrame with trade data

    Returns:
        Feature DataFrame ready for modeling
    """
    # STEP 1: Lag bricks and gamma (CRITICAL for no leakage)
    df_eff = _apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # ============================================================
    # STEP 2: BASE NUMERICS
    # ============================================================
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

    # ============================================================
    # STEP 3: BRICK KNOBS (already lagged)
    # ============================================================
    for c in BRICK_COLS:
        feats[c] = df_eff[c] if c in df_eff.columns else 0.0

    # ============================================================
    # STEP 4: ENTRY-TIME RATIOS (no prices, no time)
    # ============================================================
    feats["margin_to_entry_ratio"] = _safe_div_num(feats["margin"], feats["entry_cost"] + 1.0)
    feats["risk_percentage"] = (_safe_div_num(feats["margin"], feats["entry_cost"]) * 100).clip(-100, 100)

    feats["brick_jump_ratio"] = _safe_div_num(feats["brick_size"], feats["jump_size"] + 0.1)
    feats["brick_jump_product"] = feats["brick_size"] * feats["jump_size"]

    # ============================================================
    # STEP 5: POLYNOMIAL EXPANSIONS
    # ============================================================
    for col in ["entry_cost", "margin", "brick_size", "jump_size"]:
        feats[f"{col}_squared"] = feats[col] ** 2
        feats[f"{col}_cubed"] = feats[col] ** 3

    # ============================================================
    # STEP 6: SELECTED INTERACTIONS
    # ============================================================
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

    # ============================================================
    # STEP 7: NONLINEAR TRANSFORMS
    # ============================================================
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
        feats[f"{col}__sqrt"] = _sqrt_pos(feats[col])
        feats[f"{col}__inv_abs"] = _reciprocal_abs(feats[col])
        feats[f"{col}__tanh_z"] = _tanh_zscore(feats[col])

    # ============================================================
    # STEP 8: QUANTILE BIN DUMMIES (per symbol)
    # ============================================================
    bin_parts = []
    for col in CORE_NUMS:
        dummies = _quantile_onehots(feats[col], q=TOP_Q, prefix=f"{col}__q")
        bin_parts.append(dummies)
    if bin_parts:
        feats = pd.concat([feats] + bin_parts, axis=1)

    # ============================================================
    # STEP 9: STRUCTURE/FLOW META-FEATURES
    # ============================================================
    feats = _add_flow_structure_features(feats)

    # ============================================================
    # STEP 10: GAMMA FLOW FEATURES
    # ============================================================
    if GAMMA_COL in df_eff.columns:
        feats = _build_gamma_features(feats, df_eff)

    # ============================================================
    # STEP 11: OPTIONAL CATEGORICALS (for analysis only)
    # ============================================================
    if "quadrant" in df_eff.columns:
        feats = pd.concat([
            feats,
            pd.get_dummies(df_eff["quadrant"], prefix="desc_quadrant", drop_first=True)
        ], axis=1)
    if "desc" in df_eff.columns:
        feats = pd.concat([
            feats,
            pd.get_dummies(df_eff["desc"], prefix="desc", drop_first=True)
        ], axis=1)
    if "signal" in df_eff.columns:
        feats["signal"] = df_eff["signal"]

    # ============================================================
    # FINAL CLEANUP
    # ============================================================
    feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    feats.fillna(0, inplace=True)

    return feats


def build_label(y_raw: pd.Series) -> pd.Series:
    """
    Build binary label from PnL.

    Label = 1 if PnL < 0 (loss), else 0 (win)

    Args:
        y_raw: Raw PnL values

    Returns:
        Binary labels (0/1)
    """
    return (y_raw < 0).astype(int)


def select_model_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """
    Drop desc_* and signal columns from MODEL INPUTS.

    These columns are kept for analysis only to prevent
    a single descriptive category from dominating learning.

    Args:
        X: Feature DataFrame

    Returns:
        Feature DataFrame with excluded columns removed
    """
    if not EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL:
        return X

    cols_to_drop = [c for c in X.columns if c.startswith("desc_") or c == "signal"]
    return X.drop(columns=cols_to_drop, errors="ignore")
