"""
Data Splitting Module

Different strategies for splitting data into train/val/test sets.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def temporal_split(
    df: pd.DataFrame,
    train_pct: float = 0.6,
    val_pct: float = 0.2,
    test_pct: float = 0.2,
    time_column: Optional[str] = 'entry_date'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally (no shuffle!).

    CRITICAL: Maintains temporal ordering to prevent data leakage.

    Args:
        df: Input DataFrame (must be sorted by time_column)
        train_pct: Training set percentage
        val_pct: Validation set percentage
        test_pct: Test set percentage
        time_column: Column to check temporal ordering

    Returns:
        Tuple of (train_df, val_df, test_df)

    Raises:
        ValueError: If percentages don't sum to 1.0 or data not sorted
    """
    # Validate percentages
    if not np.isclose(train_pct + val_pct + test_pct, 1.0):
        raise ValueError(
            f"Percentages must sum to 1.0, got {train_pct + val_pct + test_pct}"
        )

    # Verify temporal ordering if time column exists
    if time_column and time_column in df.columns:
        if not df[time_column].is_monotonic_increasing:
            raise ValueError(
                f"Data must be sorted by {time_column}. "
                f"Call df.sort_values('{time_column}') first!"
            )

    n = len(df)
    train_end = int(n * train_pct)
    val_end = int(n * (train_pct + val_pct))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(f"Temporal split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # Log date ranges if time column exists
    if time_column and time_column in df.columns:
        logger.info(f"Train: {train_df[time_column].min()} to {train_df[time_column].max()}")
        logger.info(f"Val: {val_df[time_column].min()} to {val_df[time_column].max()}")
        logger.info(f"Test: {test_df[time_column].min()} to {test_df[time_column].max()}")

    return train_df, val_df, test_df


def per_group_temporal_split(
    df: pd.DataFrame,
    group_column: str,
    train_pct: float = 0.6,
    val_pct: float = 0.2,
    test_pct: float = 0.2,
    time_column: str = 'entry_date'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally per group (e.g., per ticker).

    Each group is split 60/20/20, then all groups are concatenated.

    Args:
        df: Input DataFrame
        group_column: Column to group by (e.g., 'symbol')
        train_pct: Training percentage
        val_pct: Validation percentage
        test_pct: Test percentage
        time_column: Time column for sorting

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    if group_column not in df.columns:
        raise ValueError(f"Group column '{group_column}' not found")

    train_dfs = []
    val_dfs = []
    test_dfs = []

    for group_name, group_df in df.groupby(group_column):
        # Sort by time within group
        group_df = group_df.sort_values(time_column).reset_index(drop=True)

        # Split this group
        n = len(group_df)
        train_end = int(n * train_pct)
        val_end = int(n * (train_pct + val_pct))

        train_dfs.append(group_df.iloc[:train_end])
        val_dfs.append(group_df.iloc[train_end:val_end])
        test_dfs.append(group_df.iloc[val_end:])

    # Concatenate all groups
    train_df = pd.concat(train_dfs, ignore_index=True)
    val_df = pd.concat(val_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True)

    logger.info(
        f"Per-group temporal split ({group_column}): "
        f"Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )

    return train_df, val_df, test_df
