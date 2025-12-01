"""
Base Features Module

Handles fundamental features like entry_cost and margin.
"""

import numpy as np
import pandas as pd
import logging

from .transformations import _safe_div_num
from ..config import EPS

logger = logging.getLogger(__name__)


def build_entry_cost_features(feats: pd.DataFrame, df_eff: pd.DataFrame) -> pd.DataFrame:
    """
    Build entry cost features.

    Creates:
    - entry_cost (raw)
    - entry_cost_log (log transform)

    Args:
        feats: Feature DataFrame
        df_eff: DataFrame with entry_cost column

    Returns:
        Feature DataFrame with entry cost features
    """
    if "entry_cost" in df_eff.columns:
        feats["entry_cost"] = df_eff["entry_cost"]
        feats["entry_cost_log"] = np.log1p(df_eff["entry_cost"].clip(lower=0))
    else:
        feats["entry_cost"] = 0.0
        feats["entry_cost_log"] = 0.0

    logger.debug("Added entry_cost features")
    return feats


def build_margin_features(feats: pd.DataFrame, df_eff: pd.DataFrame) -> pd.DataFrame:
    """
    Build margin features.

    Creates:
    - margin (raw)
    - margin_log (log transform)

    Args:
        feats: Feature DataFrame
        df_eff: DataFrame with margin column

    Returns:
        Feature DataFrame with margin features
    """
    if "margin" in df_eff.columns:
        feats["margin"] = df_eff["margin"]
        feats["margin_log"] = np.log1p(df_eff["margin"].clip(lower=0))
    else:
        feats["margin"] = 0.0
        feats["margin_log"] = 0.0

    logger.debug("Added margin features")
    return feats


def build_risk_features(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Build risk-related features.

    Creates:
    - margin_to_entry_ratio
    - risk_percentage

    Args:
        feats: Feature DataFrame

    Returns:
        Feature DataFrame with risk features
    """
    feats["margin_to_entry_ratio"] = _safe_div_num(
        feats["margin"],
        feats["entry_cost"] + 1.0
    )
    feats["risk_percentage"] = (
        _safe_div_num(feats["margin"], feats["entry_cost"]) * 100
    ).clip(-100, 100)

    logger.debug("Added risk features")
    return feats
