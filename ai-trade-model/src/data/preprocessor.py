"""
Data preprocessing utilities.

Handles data cleaning, temporal splitting, and validation.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def preprocess_data(
    df: pd.DataFrame,
    drop_na: bool = True,
    sort_by: Optional[str] = 'entry_date'
) -> pd.DataFrame:
    """
    Preprocess trade data.

    Args:
        df: Input DataFrame
        drop_na: Whether to drop rows with NaN
        sort_by: Column to sort by (typically time-based)

    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()

    # Sort by time if specified
    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by).reset_index(drop=True)
        logger.info(f"Sorted by {sort_by}")

    # Handle missing values
    if drop_na:
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} rows with NaN values")

    return df


def temporal_split(
    df: pd.DataFrame,
    train_pct: float = 0.6,
    val_pct: float = 0.2,
    test_pct: float = 0.2,
    time_column: str = 'entry_date'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally (no shuffle!).

    CRITICAL: This function maintains temporal ordering to prevent data leakage.

    Args:
        df: Input DataFrame (must be sorted by time_column)
        train_pct: Percentage for training (e.g., 0.6 = 60%)
        val_pct: Percentage for validation
        test_pct: Percentage for test
        time_column: Column to check temporal ordering

    Returns:
        Tuple of (train_df, val_df, test_df)

    Raises:
        ValueError: If percentages don't sum to 1.0 or data not sorted

    Example:
        >>> df = df.sort_values('entry_date')
        >>> train, val, test = temporal_split(df, 0.6, 0.2, 0.2)
    """
    # Validate percentages
    if not np.isclose(train_pct + val_pct + test_pct, 1.0):
        raise ValueError("Percentages must sum to 1.0")

    # Verify temporal ordering
    if time_column in df.columns:
        if not df[time_column].is_monotonic_increasing:
            raise ValueError(
                f"Data must be sorted by {time_column}. "
                "Call df.sort_values(time_column) first!"
            )

    n = len(df)
    train_end = int(n * train_pct)
    val_end = int(n * (train_pct + val_pct))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(f"Temporal split: Train={len(train_df)}, "
                f"Val={len(val_df)}, Test={len(test_df)}")

    # Log date ranges if time column exists
    if time_column in df.columns:
        logger.info(f"Train: {train_df[time_column].min()} to "
                   f"{train_df[time_column].max()}")
        logger.info(f"Val: {val_df[time_column].min()} to "
                   f"{val_df[time_column].max()}")
        logger.info(f"Test: {test_df[time_column].min()} to "
                   f"{test_df[time_column].max()}")

    return train_df, val_df, test_df


def check_data_leakage(
    X: pd.DataFrame,
    forbidden_features: Optional[list] = None
) -> None:
    """
    Check for potential data leakage in features.

    Args:
        X: Feature matrix
        forbidden_features: List of forbidden column names

    Raises:
        ValueError: If forbidden features are present
    """
    if forbidden_features is None:
        forbidden_features = [
            'pnl', 'exit_cost', 'exit_date', 'label',
            'trade_id', 'name', 'symbol', 'strategy'
        ]

    found_forbidden = [f for f in forbidden_features if f in X.columns]

    if found_forbidden:
        raise ValueError(
            f"LEAKAGE DETECTED! Forbidden features in X: {found_forbidden}. "
            "These must not be used as model inputs!"
        )

    logger.info("No forbidden features detected")
