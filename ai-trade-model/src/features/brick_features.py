"""
Brick Parameter Features Module

Handles all brick-related feature engineering including:
- Base brick parameters
- Brick ratios
- Brick interactions
"""

import pandas as pd
from typing import List
import logging

from .transformations import _safe_div_num
from ..config import BRICK_COLS

logger = logging.getLogger(__name__)


def build_brick_base_features(feats: pd.DataFrame, df_eff: pd.DataFrame) -> pd.DataFrame:
    """
    Build base brick parameter features (already lagged).

    Args:
        feats: Current feature DataFrame
        df_eff: DataFrame with lagged brick columns

    Returns:
        Feature DataFrame with brick base features
    """
    for c in BRICK_COLS:
        feats[c] = df_eff[c] if c in df_eff.columns else 0.0

    logger.debug(f"Added {len(BRICK_COLS)} brick base features")
    return feats


def build_brick_ratios(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Build brick ratio features.

    Creates:
    - brick_jump_ratio: brick_size / jump_size
    - brick_jump_product: brick_size * jump_size

    Args:
        feats: Feature DataFrame

    Returns:
        Feature DataFrame with ratio features
    """
    feats["brick_jump_ratio"] = _safe_div_num(
        feats["brick_size"],
        feats["jump_size"] + 0.1
    )
    feats["brick_jump_product"] = feats["brick_size"] * feats["jump_size"]

    logger.debug("Added brick ratio features")
    return feats


def build_brick_interactions(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Build brick interaction features.

    Args:
        feats: Feature DataFrame

    Returns:
        Feature DataFrame with interaction features
    """
    inter_pairs = [
        ("brick_size", "jump_size"),
        ("brick_size", "margin"),
        ("jump_size", "margin"),
    ]

    for c1, c2 in inter_pairs:
        if c1 in feats.columns and c2 in feats.columns:
            feats[f"{c1}_x_{c2}"] = feats[c1] * feats[c2]

    logger.debug(f"Added {len(inter_pairs)} brick interaction features")
    return feats
