"""
Polynomial Features Module

Handles polynomial expansions and nonlinear transforms.
"""

import numpy as np
import pandas as pd
from typing import List
import logging

from .transformations import _safe_div_num
from ..config import EPS

logger = logging.getLogger(__name__)


def build_polynomial_expansions(
    feats: pd.DataFrame,
    columns: List[str] = None
) -> pd.DataFrame:
    """
    Build polynomial expansion features (squared, cubed).

    Args:
        feats: Feature DataFrame
        columns: Columns to expand (default: entry_cost, margin, brick_size, jump_size)

    Returns:
        Feature DataFrame with polynomial features
    """
    if columns is None:
        columns = ["entry_cost", "margin", "brick_size", "jump_size"]

    count = 0
    for col in columns:
        if col in feats.columns:
            feats[f"{col}_squared"] = feats[col] ** 2
            feats[f"{col}_cubed"] = feats[col] ** 3
            count += 2

    logger.debug(f"Added {count} polynomial features")
    return feats


def build_nonlinear_transforms(
    feats: pd.DataFrame,
    columns: List[str] = None
) -> pd.DataFrame:
    """
    Build nonlinear transformation features.

    Creates:
    - Square root transforms
    - Reciprocal transforms
    - Tanh z-score transforms

    Args:
        feats: Feature DataFrame
        columns: Columns to transform

    Returns:
        Feature DataFrame with nonlinear transforms
    """
    if columns is None:
        columns = ["entry_cost", "margin", "brick_size", "jump_size"]

    count = 0
    for col in columns:
        if col not in feats.columns:
            continue

        # Square root
        feats[f"{col}_sqrt"] = np.sqrt(feats[col].clip(lower=0))

        # Reciprocal
        feats[f"{col}_reciprocal"] = _safe_div_num(1.0, feats[col])

        # Tanh of z-score
        mean_val = feats[col].mean()
        std_val = feats[col].std() + EPS
        z_score = (feats[col] - mean_val) / std_val
        feats[f"{col}_tanh_z"] = np.tanh(z_score)

        count += 3

    logger.debug(f"Added {count} nonlinear transform features")
    return feats


def build_interaction_features(
    feats: pd.DataFrame,
    pairs: List[tuple] = None
) -> pd.DataFrame:
    """
    Build interaction features (cross-products).

    Args:
        feats: Feature DataFrame
        pairs: List of (col1, col2) tuples for interactions

    Returns:
        Feature DataFrame with interaction features
    """
    if pairs is None:
        pairs = [
            ("entry_cost", "margin"),
            ("brick_jump_ratio", "margin_to_entry_ratio"),
        ]

    count = 0
    for c1, c2 in pairs:
        if c1 in feats.columns and c2 in feats.columns:
            feats[f"{c1}_x_{c2}"] = feats[c1] * feats[c2]
            count += 1

    logger.debug(f"Added {count} interaction features")
    return feats
