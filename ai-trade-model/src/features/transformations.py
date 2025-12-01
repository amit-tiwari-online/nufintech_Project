"""
Feature Transformations
=======================

This module contains low-level feature transformation functions:
- Brick and gamma lagging (prevent data leakage)
- Safe mathematical operations
- Quantile binning
- Entropy calculations
"""

import numpy as np
import pandas as pd
from typing import Optional

from ..config import (
    BRICK_COLS,
    GAMMA_COL,
    GAMMA_WALL_COLS,
    SYMBOL_COL,
    DATE_COL,
    TOP_Q,
    EPS
)


def _apply_brick_shift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag all BRICK_COLS and all GAMMA/WALL columns by 1 within each symbol (sorted by DATE_COL if present).

    This ensures we only use information from previous bars at entry time.
    **CRITICAL FOR PREVENTING DATA LEAKAGE**

    Args:
        df: DataFrame with brick/gamma features

    Returns:
        DataFrame with lagged brick/gamma columns
    """
    df = df.copy()
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    def _shift_block(block: pd.DataFrame) -> pd.DataFrame:
        if DATE_COL in block.columns:
            block = block.sort_values(DATE_COL)
        # Lag brick columns
        for c in BRICK_COLS:
            if c in block.columns:
                block[c] = block[c].shift(1)
        # Lag all gamma/wall columns
        for c in GAMMA_WALL_COLS:
            if c in block.columns:
                block[c] = block[c].shift(1)
        return block

    if SYMBOL_COL in df.columns:
        df = df.groupby(SYMBOL_COL, group_keys=False, sort=False).apply(_shift_block)
    else:
        df = _shift_block(df)
    return df


def _safe_div_num(a: pd.Series, b: pd.Series, eps: float = EPS) -> pd.Series:
    """
    Safe division with epsilon to avoid division by zero.

    Formula: a / (|b| + eps)

    Args:
        a: Numerator series
        b: Denominator series
        eps: Small constant for numerical stability

    Returns:
        Series with safe division results
    """
    return a / (b.replace(0, np.nan).abs() + eps)


def _quantile_onehots(s: pd.Series, q: int = TOP_Q, prefix: str = "") -> pd.DataFrame:
    """
    Per-symbol equal-frequency binning (q-tiles) -> one-hot encoding (drop_first).

    This creates quantile-based bins and converts to one-hot encoded features.
    Unified across symbols later (union + reindex).

    Args:
        s: Series to bin
        q: Number of quantile bins
        prefix: Prefix for column names

    Returns:
        DataFrame with one-hot encoded quantile bins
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
    """
    Sign function: returns -1, 0, or 1.

    Args:
        x: Input series

    Returns:
        Series with signs (-1, 0, 1)
    """
    return np.sign(x.fillna(0.0))


def _entropy_of_vec(vec: pd.DataFrame, prefix: str) -> pd.Series:
    """
    Shannon entropy over row-wise mini-histograms (3 bins, fixed edges via pooled quantiles).

    This calculates the entropy of each row, measuring the randomness/chaos
    in the distribution of values across columns.

    Assumes 'vec' columns are lagged-only (no future info).

    Args:
        vec: DataFrame where each row represents a vector to compute entropy for
        prefix: Prefix for output series name

    Returns:
        Series with entropy values for each row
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
