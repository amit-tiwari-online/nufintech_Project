"""
Quantile Features Module

Handles quantile binning and discretization.
"""

import pandas as pd
from typing import List
import logging

from .transformations import _quantile_onehots
from ..config import TOP_Q

logger = logging.getLogger(__name__)


def build_quantile_features(
    feats: pd.DataFrame,
    columns: List[str] = None,
    q: int = None
) -> pd.DataFrame:
    """
    Build quantile bin dummy features.

    Creates one-hot encoded quantile bins for specified columns.

    Args:
        feats: Feature DataFrame
        columns: Columns to bin (default: key features)
        q: Number of quantiles (default: TOP_Q from config)

    Returns:
        Feature DataFrame with quantile features
    """
    if columns is None:
        columns = [
            "entry_cost", "margin", "brick_size", "jump_size",
            "margin_to_entry_ratio", "brick_jump_ratio"
        ]

    if q is None:
        q = TOP_Q

    count = 0
    for base in columns:
        if base not in feats.columns:
            continue

        dummies = _quantile_onehots(feats[base], q=q, prefix=f"{base}__q")
        feats = pd.concat([feats, dummies], axis=1)
        count += len(dummies.columns)

    logger.debug(f"Added {count} quantile features")
    return feats
