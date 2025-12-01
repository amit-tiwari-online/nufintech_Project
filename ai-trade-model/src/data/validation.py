"""
Data Validation Module

Handles data quality checks and validation.
"""

import pandas as pd
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def validate_required_columns(df: pd.DataFrame, required_columns: List[str]) -> None:
    """
    Validate that DataFrame has required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names

    Raises:
        ValueError: If required columns are missing
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"All {len(required_columns)} required columns present")


def validate_temporal_order(
    df: pd.DataFrame,
    time_column: str = 'entry_date'
) -> bool:
    """
    Check if data is sorted by time.

    Args:
        df: DataFrame to check
        time_column: Name of time column

    Returns:
        True if sorted, False otherwise
    """
    if time_column not in df.columns:
        logger.warning(f"Time column '{time_column}' not found")
        return False

    is_sorted = df[time_column].is_monotonic_increasing

    if is_sorted:
        logger.info(f"Data is properly sorted by {time_column}")
    else:
        logger.warning(f"Data is NOT sorted by {time_column}")

    return is_sorted


def check_missing_values(df: pd.DataFrame, threshold: float = 0.5) -> pd.Series:
    """
    Check for missing values in DataFrame.

    Args:
        df: DataFrame to check
        threshold: Warn if missing percentage exceeds this

    Returns:
        Series with missing value counts per column
    """
    missing = df.isna().sum()
    missing_pct = (missing / len(df)) * 100

    high_missing = missing_pct[missing_pct > threshold * 100]

    if len(high_missing) > 0:
        logger.warning(
            f"{len(high_missing)} columns have >{threshold*100}% missing values"
        )
        for col in high_missing.index:
            logger.warning(f"  {col}: {missing_pct[col]:.1f}% missing")

    return missing


def check_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> int:
    """
    Check for duplicate rows.

    Args:
        df: DataFrame to check
        subset: Columns to check for duplicates

    Returns:
        Number of duplicate rows
    """
    n_duplicates = df.duplicated(subset=subset).sum()

    if n_duplicates > 0:
        logger.warning(f"Found {n_duplicates} duplicate rows")
    else:
        logger.info("No duplicate rows found")

    return n_duplicates


def check_data_types(df: pd.DataFrame, expected_types: dict) -> None:
    """
    Verify column data types.

    Args:
        df: DataFrame to check
        expected_types: Dict of {column: expected_dtype}

    Raises:
        TypeError: If data types don't match
    """
    mismatches = []

    for col, expected_dtype in expected_types.items():
        if col not in df.columns:
            continue

        actual_dtype = df[col].dtype

        if actual_dtype != expected_dtype:
            mismatches.append(
                f"{col}: expected {expected_dtype}, got {actual_dtype}"
            )

    if mismatches:
        raise TypeError(f"Data type mismatches: {mismatches}")

    logger.info("All data types match expectations")
