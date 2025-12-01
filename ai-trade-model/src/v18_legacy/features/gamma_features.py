"""
Gamma Features
==============

This module builds gamma-structure features from the **lagged** gamma distance column.
All features are derived from entry-time only information (no lookahead).
"""

import numpy as np
import pandas as pd

from ..config import GAMMA_COL, TOP_Q, EPS
from .transformations import _quantile_onehots


def _build_gamma_features(feats: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive gamma-structure features from the **lagged** gamma distance column.

    Features include:
    - Gamma oscillator (normalized, bounded [-1, 1])
    - Direction and crossovers
    - Zone classification (Deep Long Gamma, Neutral, Deep Short Gamma)
    - Local peaks and troughs
    - Volatility and smoothing
    - Quantile binning
    - Interactions with core structure features

    Args:
        feats: Current feature DataFrame
        raw_df: Raw DataFrame containing gamma column

    Returns:
        Feature DataFrame with added gamma features
    """
    g = raw_df[GAMMA_COL] if GAMMA_COL in raw_df.columns else pd.Series(0.0, index=feats.index)
    g = g.fillna(0.0)

    # Normalize to bounded oscillator: z-score -> tanh squash
    g_mean = g.rolling(100, min_periods=5).mean()
    g_std = g.rolling(100, min_periods=5).std().replace(0, np.nan).fillna(
        g.std() if np.isfinite(g.std()) else 1.0
    )
    gamma_osc = np.tanh((g - g_mean) / (g_std + EPS))

    feats["gamma_osc"] = gamma_osc
    feats["gamma_dir"] = np.sign(gamma_osc.diff().fillna(0.0))
    feats["gamma_cross"] = (np.sign(gamma_osc) != np.sign(gamma_osc.shift(1))).astype(int)

    # Zones (dealer regime)
    zones = pd.cut(
        gamma_osc,
        bins=[-1.1, -0.5, 0.5, 1.1],
        labels=["Deep_LongGamma", "Neutral", "Deep_ShortGamma"]
    )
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
