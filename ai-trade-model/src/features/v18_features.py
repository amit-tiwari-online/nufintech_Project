"""
V18 Feature Engineering - Integrated from existing codebase.

This module contains the production-tested V18 feature engineering pipeline.
Imported from trade-loss-prediction/v18_modular/features/
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

# Constants from V18
BRICK_COLS = ['brick_size', 'jump_size', 'margin', 'reversal_bricks_no_delay']
GAMMA_COL = 'net_gex'
EPS = 1e-8


def apply_brick_shift(df: pd.DataFrame, shift_amount: int = 1) -> pd.DataFrame:
    """
    Apply shift to brick columns and gamma to prevent lookahead bias.

    CRITICAL: This is the core leakage prevention mechanism from V18.

    Args:
        df: Input DataFrame
        shift_amount: Number of periods to shift (default: 1)

    Returns:
        DataFrame with shifted columns
    """
    df_eff = df.copy()

    # Shift brick columns
    for col in BRICK_COLS:
        if col in df_eff.columns:
            df_eff[col] = df_eff[col].shift(shift_amount)
            logger.debug(f"Shifted {col} by {shift_amount}")

    # Shift gamma
    if GAMMA_COL in df_eff.columns:
        df_eff[GAMMA_COL] = df_eff[GAMMA_COL].shift(shift_amount)
        logger.debug(f"Shifted {GAMMA_COL} by {shift_amount}")

    return df_eff


def safe_div(num: pd.Series, denom: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """Safe division to avoid divide by zero."""
    return num / (denom + EPS)


def build_v18_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build V18 production features.

    This is the proven feature engineering pipeline from V18 that achieves
    AUC-ROC of 0.65-0.81 across different test scenarios.

    Pipeline:
    1. Lag all brick columns and gamma by 1 period (prevent lookahead)
    2. Build base numeric features (entry_cost, margin, etc.)
    3. Create ratios and transformations
    4. Add polynomial expansions
    5. Create feature interactions
    6. Add nonlinear transforms

    Args:
        df: Raw DataFrame with trade data

    Returns:
        Feature DataFrame ready for modeling

    Example:
        >>> df = load_trade_data('data/trades.csv')
        >>> X = build_v18_features(df)
    """
    logger.info("Building V18 features...")

    # Step 1: Lag brick columns and gamma
    df_eff = apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # Step 2: Base numerics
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

    # Step 3: Brick knobs (already lagged)
    for c in BRICK_COLS:
        feats[c] = df_eff[c] if c in df_eff.columns else 0.0

    # Step 4: Entry-time ratios
    feats["margin_to_entry_ratio"] = safe_div(
        feats["margin"],
        feats["entry_cost"] + 1.0
    )
    feats["risk_percentage"] = (
        safe_div(feats["margin"], feats["entry_cost"]) * 100
    ).clip(-100, 100)

    feats["brick_jump_ratio"] = safe_div(
        feats["brick_size"],
        feats["jump_size"] + 0.1
    )
    feats["brick_jump_product"] = feats["brick_size"] * feats["jump_size"]

    # Step 5: Polynomial expansions
    for col in ["entry_cost", "margin", "brick_size", "jump_size"]:
        if col in feats.columns:
            feats[f"{col}_squared"] = feats[col] ** 2
            feats[f"{col}_cubed"] = feats[col] ** 3

    # Step 6: Feature interactions
    inter_pairs = [
        ("brick_size", "jump_size"),
        ("brick_size", "margin"),
        ("jump_size", "margin"),
        ("entry_cost", "margin"),
    ]

    for c1, c2 in inter_pairs:
        if c1 in feats.columns and c2 in feats.columns:
            feats[f"{c1}_x_{c2}"] = feats[c1] * feats[c2]

    # Step 7: Nonlinear transforms
    numeric_cols = ["entry_cost", "margin", "brick_size", "jump_size"]
    for col in numeric_cols:
        if col in feats.columns:
            # Square root
            feats[f"{col}_sqrt"] = np.sqrt(feats[col].clip(lower=0))

            # Reciprocal
            feats[f"{col}_reciprocal"] = safe_div(1.0, feats[col])

            # Tanh of z-score
            mean_val = feats[col].mean()
            std_val = feats[col].std() + EPS
            z_score = (feats[col] - mean_val) / std_val
            feats[f"{col}_tanh_z"] = np.tanh(z_score)

    logger.info(f"V18 features built: {len(feats.columns)} features")

    return feats


def build_gamma_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build gamma-specific features from V18.

    Args:
        df: DataFrame with gamma columns

    Returns:
        DataFrame with gamma features
    """
    feats = pd.DataFrame(index=df.index)

    # Add gamma features if available
    gamma_cols = [
        'net_gex', 'gamma_flip_strike_perc',
        'max_call_wall_strike_perc', 'min_put_wall_strike_perc'
    ]

    for col in gamma_cols:
        if col in df.columns:
            # Lagged version
            feats[f"{col}_lag1"] = df[col].shift(1)

            # Rolling statistics (on lagged data)
            lagged = df[col].shift(1)
            feats[f"{col}_ma5"] = lagged.rolling(5).mean()
            feats[f"{col}_ma10"] = lagged.rolling(10).mean()
            feats[f"{col}_std10"] = lagged.rolling(10).std()

    return feats
