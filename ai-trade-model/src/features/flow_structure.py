"""
Flow Structure Features
=======================

This module builds higher-level flow/structure descriptors from lagged bricks/ratios.
These features capture volatility geometry, flow dynamics, and risk alignment.
"""

import numpy as np
import pandas as pd

from ..config import EPS, TOP_Q
from .transformations import _safe_div_num, _sign, _entropy_of_vec, _quantile_onehots


def _add_flow_structure_features(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Add explicit Structure/Flow descriptors built from lagged bricks/ratios.

    Features include:
    1. Volatility geometry (compression index, regime delta, elastic energy)
    2. Flow momentum (continuity, reversal intensity, curvature)
    3. Risk-exposure alignment (elasticity, overextension, leverage divergence)
    4. Stability/chaos proxies (local Lyapunov, entropy)
    5. Meta regime quantiles

    All features are derived from lagged values only (no lookahead).

    Args:
        feats: Current feature DataFrame

    Returns:
        Feature DataFrame with added flow/structure features
    """
    need_cols = [
        "entry_cost", "margin",
        "brick_size", "jump_size", "jump_size_no_delay", "reversal_bricks_no_delay",
        "margin_to_entry_ratio", "brick_jump_ratio", "brick_jump_product",
    ]
    for c in need_cols:
        if c not in feats.columns:
            feats[c] = 0.0

    # ============================================================
    # 1. VOLATILITY GEOMETRY
    # ============================================================
    feats["flow_compression_index"] = _safe_div_num(
        feats["brick_jump_ratio"],
        feats["brick_jump_ratio"].shift(1)
    )

    feats["vol_regime_delta"] = _safe_div_num(
        feats["brick_size"] - feats["brick_size"].shift(1),
        feats["brick_size"].shift(1).abs() + EPS
    )

    feats["elastic_energy"] = (
        (feats["brick_size"] / (feats["jump_size"] + EPS)) ** 2
    ) * feats["margin_to_entry_ratio"]

    # ============================================================
    # 2. FLOW MOMENTUM
    # ============================================================
    feats["flow_continuity"] = (
        (feats["jump_size"] - feats["jump_size"].shift(1)) *
        (feats["brick_size"] - feats["brick_size"].shift(1))
    )

    feats["reversal_intensity"] = (
        feats["reversal_bricks_no_delay"] - feats["reversal_bricks_no_delay"].shift(1)
    ).abs()

    feats["flow_curvature"] = (
        feats["brick_jump_ratio"] -
        2.0 * feats["brick_jump_ratio"].shift(1) +
        feats["brick_jump_ratio"].shift(2)
    )

    # ============================================================
    # 3. RISK-EXPOSURE ALIGNMENT
    # ============================================================
    feats["risk_elasticity"] = _safe_div_num(feats["margin"], feats["brick_size"])

    feats["overextension_ratio"] = _safe_div_num(
        feats["margin_to_entry_ratio"],
        feats["brick_jump_product"]
    )

    feats["leverage_divergence"] = (
        (feats["margin_to_entry_ratio"] - feats["margin_to_entry_ratio"].shift(1)) *
        _sign(feats["brick_jump_ratio"] - feats["brick_jump_ratio"].shift(1))
    )

    # ============================================================
    # 4. STABILITY / CHAOS PROXIES
    # ============================================================
    feats["local_lyapunov"] = _safe_div_num(
        (feats["brick_jump_ratio"] - feats["brick_jump_ratio"].shift(1)).abs(),
        feats["brick_jump_ratio"].shift(1).abs() + EPS
    )

    # Past-only entropy on compression (N=3)
    bjr_t = feats["brick_jump_ratio"]
    ent3 = _entropy_of_vec(
        pd.DataFrame({
            "t": bjr_t,
            "t-1": bjr_t.shift(1),
            "t-2": bjr_t.shift(2)
        }),
        prefix="brick_jump_ratio"
    )
    feats["brick_jump_ratio_entropy3"] = ent3

    # ============================================================
    # 5. META REGIME QUANTILES
    # ============================================================
    for base in ["flow_compression_index", "flow_curvature", "risk_elasticity"]:
        dummies = _quantile_onehots(feats[base], q=TOP_Q, prefix=f"{base}__q")
        feats = pd.concat([feats, dummies], axis=1)

    return feats
