"""
V18 Complete Feature Pipeline

Orchestrates all V18 feature modules into a single pipeline.
This is the main entry point for V18 feature engineering.
"""

import pandas as pd
import logging

from .transformations import _apply_brick_shift
from .base_features import (
    build_entry_cost_features,
    build_margin_features,
    build_risk_features
)
from .brick_features import (
    build_brick_base_features,
    build_brick_ratios,
    build_brick_interactions
)
from .polynomial_features import (
    build_polynomial_expansions,
    build_nonlinear_transforms,
    build_interaction_features
)
from .quantile_features import build_quantile_features
from .gamma_features import _build_gamma_features
from .gamma_wall_features import _build_gamma_wall_features
from .flow_structure import _add_flow_structure_features

logger = logging.getLogger(__name__)


def build_v18_complete_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build COMPLETE V18 production features using modular pipeline.

    Pipeline (modular):
    1. Lag brick columns and ALL gamma/wall columns (prevent lookahead)
    2. Base features (entry_cost, margin) - base_features module
    3. Brick features (parameters, ratios) - brick_features module
    4. Risk features (ratios, percentages) - base_features module
    5. Polynomial features (expansions, transforms) - polynomial_features module
    6. Interaction features - polynomial_features module
    7. Quantile features - quantile_features module
    8. Flow structure features - flow_structure module
    9. Gamma/wall features - gamma_wall_features module (30 base + derived)

    Args:
        df: Raw DataFrame with trade data

    Returns:
        Complete feature DataFrame with 100-120+ features

    Example:
        >>> df = load_trade_data('data/trades.csv')
        >>> X = build_v18_complete_features(df)
        >>> print(f"Features: {len(X.columns)}")
        Features: 120+
    """
    logger.info("Building COMPLETE V18 features (modular pipeline)...")

    # STEP 1: Lag bricks and gamma (CRITICAL for no leakage)
    df_eff = _apply_brick_shift(df)
    feats = pd.DataFrame(index=df_eff.index)

    # STEP 2: Base features (entry_cost, margin)
    feats = build_entry_cost_features(feats, df_eff)
    feats = build_margin_features(feats, df_eff)

    # STEP 3: Brick features
    feats = build_brick_base_features(feats, df_eff)
    feats = build_brick_ratios(feats)

    # STEP 4: Risk features
    feats = build_risk_features(feats)

    # STEP 5: Polynomial expansions
    feats = build_polynomial_expansions(feats)

    # STEP 6: Brick interactions
    feats = build_brick_interactions(feats)

    # STEP 7: General interactions
    feats = build_interaction_features(feats)

    # STEP 8: Nonlinear transforms
    feats = build_nonlinear_transforms(feats)

    # STEP 9: Quantile features
    feats = build_quantile_features(feats)

    # STEP 10: Flow/structure meta-features
    feats = _add_flow_structure_features(feats)
    logger.info("Flow/structure features added")

    # STEP 11: Gamma/wall features (comprehensive - 30 base columns + derived)
    feats = _build_gamma_wall_features(feats, df_eff)
    logger.info("Gamma/wall features added (30 base + derived)")

    logger.info(f"COMPLETE V18 features built: {len(feats.columns)} features")
    logger.info("All features generated through modular pipeline")

    return feats
