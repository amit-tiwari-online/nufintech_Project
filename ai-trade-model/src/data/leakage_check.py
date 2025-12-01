"""
Data Leakage Detection Module

Checks for potential data leakage in features.
"""

import pandas as pd
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


# Default forbidden features
FORBIDDEN_FEATURES = [
    'pnl', 'exit_cost', 'exit_date', 'label',
    'trade_id', 'name', 'symbol', 'strategy', 'signal'
]


def check_forbidden_features(
    X: pd.DataFrame,
    forbidden: Optional[List[str]] = None
) -> None:
    """
    Check if DataFrame contains forbidden features.

    Args:
        X: Feature matrix
        forbidden: List of forbidden column names

    Raises:
        ValueError: If forbidden features are present
    """
    if forbidden is None:
        forbidden = FORBIDDEN_FEATURES

    found_forbidden = [f for f in forbidden if f in X.columns]

    if found_forbidden:
        raise ValueError(
            f"LEAKAGE DETECTED! Forbidden features in X: {found_forbidden}. "
            "These represent future information or IDs and must NOT be used!"
        )

    logger.info("✓ No forbidden features detected")


def check_future_data_columns(X: pd.DataFrame) -> None:
    """
    Check for columns that might contain future data.

    Args:
        X: Feature matrix

    Raises:
        ValueError: If suspicious columns found
    """
    suspicious_patterns = ['exit', 'outcome', 'result', 'future']

    suspicious_cols = []
    for col in X.columns:
        col_lower = col.lower()
        if any(pattern in col_lower for pattern in suspicious_patterns):
            suspicious_cols.append(col)

    if suspicious_cols:
        logger.warning(
            f"Found columns with suspicious names: {suspicious_cols}. "
            "Please verify these don't contain future information."
        )


def check_constant_features(X: pd.DataFrame, threshold: float = 0.99) -> List[str]:
    """
    Check for constant or near-constant features.

    Args:
        X: Feature matrix
        threshold: If more than this % of values are same, flag as constant

    Returns:
        List of constant feature names
    """
    constant_features = []

    for col in X.columns:
        if X[col].dtype in ['object', 'category']:
            continue

        value_counts = X[col].value_counts(normalize=True)
        if len(value_counts) > 0 and value_counts.iloc[0] > threshold:
            constant_features.append(col)

    if constant_features:
        logger.warning(
            f"Found {len(constant_features)} near-constant features: "
            f"{constant_features[:5]}..."
        )

    return constant_features


def verify_lag_applied(
    df_original: pd.DataFrame,
    df_lagged: pd.DataFrame,
    columns: List[str],
    lag: int = 1
) -> bool:
    """
    Verify that columns were properly lagged.

    Args:
        df_original: Original DataFrame
        df_lagged: DataFrame after lagging
        columns: Columns that should be lagged
        lag: Expected lag amount

    Returns:
        True if lag correctly applied
    """
    for col in columns:
        if col not in df_original.columns or col not in df_lagged.columns:
            continue

        # Check if first 'lag' values are NaN in lagged version
        if not df_lagged[col].iloc[:lag].isna().all():
            logger.warning(
                f"Column '{col}' may not be properly lagged. "
                f"First {lag} values should be NaN."
            )
            return False

        # Check if values are shifted correctly
        orig_values = df_original[col].iloc[:-lag].values
        lagged_values = df_lagged[col].iloc[lag:].values

        if not (orig_values == lagged_values).all():
            logger.warning(f"Column '{col}' values don't match expected lag pattern")
            return False

    logger.info(f"✓ Lag of {lag} correctly applied to {len(columns)} columns")
    return True
