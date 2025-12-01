"""
V18 Complete Feature Engineering - Full Implementation

This module contains the COMPLETE V18 feature engineering pipeline including:
- Brick parameter features (lagged)
- Gamma features (oscillators, zones, peaks/troughs)
- Flow structure features (compression, curvature, elasticity)
- Call/Put wall features
- All transformations and interactions

Imported directly from production v18_modular codebase.
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

# Import V18 components
from .transformations import (
    _apply_brick_shift,
    _safe_div_num,
    _quantile_onehots
)
from .gamma_features import _build_gamma_features
from .flow_structure import _add_flow_structure_features
from ..config import (
    BRICK_COLS,
    GAMMA_COL,
    TOP_Q,
    EPS,
    TARGET_COL
)

logger = logging.getLogger(__name__)


def build_v18_complete_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build COMPLETE V18 production features.

    This is the full V18 pipeline with ALL features:
    1. Lag brick columns and gamma (prevent lookahead)
    2. Base numeric features (entry_cost, margin with log transforms)
    3. Brick knobs (already lagged)
    4. Entry-time ratios
    5. Polynomial expansions (squared, cubed)
    6. Feature interactions
    7. Nonlinear transforms (sqrt, reciprocal, tanh z-score)
    8. Quantile binning
    9. Flow/structure meta-features
    10. Gamma features (oscillators, zones, peaks/troughs)

    Args:
        df: Raw DataFrame with trade data

    Returns:
        Complete feature DataFrame with 100+ features

    Example:
        >>> df = load_trade_data('data/trades.csv')
        >>> X = build_v18_complete_features(df)
        >>> print(f"Features: {len(X.columns)}")
        Features: 120+
    """
    logger.info("Building COMPLETE V18 features...")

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
    # STEP 4: ENTRY-TIME RATIOS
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
        ("entry_cost", "margin"),
        ("brick_jump_ratio", "margin_to_entry_ratio"),
    ]

    for c1, c2 in inter_pairs:
        feats[f"{c1}_x_{c2}"] = feats[c1] * feats[c2]

    # ============================================================
    # STEP 7: NONLINEAR TRANSFORMS
    # ============================================================
    numeric_cols = ["entry_cost", "margin", "brick_size", "jump_size"]
    for col in numeric_cols:
        # Square root
        feats[f"{col}_sqrt"] = np.sqrt(feats[col].clip(lower=0))

        # Reciprocal
        feats[f"{col}_reciprocal"] = _safe_div_num(1.0, feats[col])

        # Tanh of z-score
        mean_val = feats[col].mean()
        std_val = feats[col].std() + EPS
        z_score = (feats[col] - mean_val) / std_val
        feats[f"{col}_tanh_z"] = np.tanh(z_score)

    # ============================================================
    # STEP 8: QUANTILE BINNING (per symbol)
    # ============================================================
    for base in ["entry_cost", "margin", "brick_size", "jump_size",
                 "margin_to_entry_ratio", "brick_jump_ratio"]:
        if base in feats.columns:
            dummies = _quantile_onehots(feats[base], q=TOP_Q, prefix=f"{base}__q")
            feats = pd.concat([feats, dummies], axis=1)

    # ============================================================
    # STEP 9: FLOW/STRUCTURE META-FEATURES
    # ============================================================
    feats = _add_flow_structure_features(feats)
    logger.info("Flow/structure features added")

    # ============================================================
    # STEP 10: GAMMA FEATURES
    # ============================================================
    feats = _build_gamma_features(feats, df_eff)
    logger.info("Gamma features added")

    logger.info(f"COMPLETE V18 features built: {len(feats.columns)} features")

    return feats
