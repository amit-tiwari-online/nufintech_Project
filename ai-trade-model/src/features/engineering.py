"""
Feature engineering utilities.

CRITICAL: All time-series features must be lagged to prevent data leakage!
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def build_lagged_features(
    df: pd.DataFrame,
    columns: List[str],
    lags: List[int] = [1]
) -> pd.DataFrame:
    """
    Create lagged features to prevent data leakage.

    CRITICAL: This function shifts features by N periods to ensure
    we only use past information for prediction.

    Args:
        df: Input DataFrame
        columns: Columns to lag
        lags: List of lag periods (e.g., [1, 5, 10])

    Returns:
        DataFrame with lagged features added

    Raises:
        ValueError: If lag value is invalid
        KeyError: If column doesn't exist

    Example:
        >>> df = build_lagged_features(df, ['net_gex'], lags=[1, 5, 10])
        >>> # Creates: net_gex_lag1, net_gex_lag5, net_gex_lag10
    """
    df = df.copy()

    # Validate lags
    if any(lag < 1 for lag in lags):
        raise ValueError("All lag values must be >= 1")

    # Validate columns
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    # Create lagged features
    for col in columns:
        for lag in lags:
            new_col = f"{col}_lag{lag}"
            df[new_col] = df[col].shift(lag)
            logger.debug(f"Created {new_col}")

    logger.info(f"Created {len(columns) * len(lags)} lagged features")

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features for modeling.

    This is the main feature engineering pipeline.
    Add your custom feature engineering here.

    Args:
        df: Input DataFrame with raw trade data

    Returns:
        DataFrame with engineered features

    Example:
        >>> X = build_features(train_df)
    """
    df = df.copy()

    logger.info("Building features...")

    # 1. Lag critical time-series features
    time_series_cols = [
        'net_gex',
        'gamma_flip_strike_perc',
        'max_call_wall_strike_perc',
        'min_put_wall_strike_perc'
    ]

    # Only lag columns that exist
    existing_ts_cols = [col for col in time_series_cols if col in df.columns]
    if existing_ts_cols:
        df = build_lagged_features(df, existing_ts_cols, lags=[1])

    # 2. Create ratio features
    if 'margin' in df.columns and 'entry_cost' in df.columns:
        df['margin_to_entry_ratio'] = df['margin'] / (df['entry_cost'] + 1e-8)
        logger.debug("Created margin_to_entry_ratio")

    if 'brick_size' in df.columns and 'jump_size' in df.columns:
        df['brick_jump_ratio'] = df['brick_size'] / (df['jump_size'] + 1e-8)
        logger.debug("Created brick_jump_ratio")

    # 3. Create interaction features
    if 'brick_size' in df.columns and 'margin' in df.columns:
        df['brick_margin_interaction'] = df['brick_size'] * df['margin']
        logger.debug("Created brick_margin_interaction")

    # 4. Log transforms (for skewed features)
    if 'entry_cost' in df.columns:
        df['log_entry_cost'] = np.log1p(df['entry_cost'])
        logger.debug("Created log_entry_cost")

    if 'margin' in df.columns:
        df['log_margin'] = np.log1p(df['margin'])
        logger.debug("Created log_margin")

    logger.info(f"Feature engineering complete. Total columns: {len(df.columns)}")

    return df


def create_rolling_features(
    df: pd.DataFrame,
    column: str,
    windows: List[int] = [5, 10, 20]
) -> pd.DataFrame:
    """
    Create rolling window features (LAGGED!).

    IMPORTANT: Features are shifted BEFORE rolling calculation
    to prevent data leakage.

    Args:
        df: Input DataFrame
        column: Column to calculate rolling stats on
        windows: Window sizes for rolling calculations

    Returns:
        DataFrame with rolling features

    Example:
        >>> df = create_rolling_features(df, 'net_gex', windows=[10, 20])
        >>> # Creates: net_gex_ma10, net_gex_ma20, etc.
    """
    df = df.copy()

    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")

    for window in windows:
        # Shift BEFORE calculating rolling stats!
        shifted = df[column].shift(1)

        # Rolling mean
        df[f'{column}_ma{window}'] = shifted.rolling(window).mean()

        # Rolling std
        df[f'{column}_std{window}'] = shifted.rolling(window).std()

        # Rolling min/max
        df[f'{column}_min{window}'] = shifted.rolling(window).min()
        df[f'{column}_max{window}'] = shifted.rolling(window).max()

        logger.debug(f"Created rolling features for {column} (window={window})")

    return df
