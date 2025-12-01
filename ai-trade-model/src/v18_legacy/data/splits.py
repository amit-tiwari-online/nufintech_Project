"""
Data Splitting Functions
========================

This module provides temporal splitting strategies for time-series data.
"""

import pandas as pd
from typing import Dict, List, Tuple

from ..config import DATE_COL, TEMPORAL_TRAIN_RATIO, TEMPORAL_VAL_RATIO
from ..features import merge_tickers


def temporal_split_data(
    ticker_feats: Dict[str, Tuple],
    tickers: List[str],
    train_pct: float = TEMPORAL_TRAIN_RATIO,
    val_pct: float = TEMPORAL_VAL_RATIO
) -> Tuple[Tuple[pd.DataFrame, pd.Series, pd.DataFrame], ...]:
    """
    Split data temporally (by timestamp) - GLOBAL APPROACH.

    Strategy:
    1. Merge all tickers first
    2. Sort by timestamp
    3. Split into train/val/test by time

    Args:
        ticker_feats: Dictionary ticker -> (X, y, df)
        tickers: List of tickers to include
        train_pct: Training set percentage (default 0.60)
        val_pct: Validation set percentage (default 0.20)

    Returns:
        Tuple of (train_tuple, val_tuple, test_tuple)
        Each tuple is (X, y, df)
    """
    # Merge all data
    X_all, y_all, df_all = merge_tickers(ticker_feats, tickers)

    if X_all.empty:
        empty_result = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())
        return empty_result, empty_result, empty_result

    # Find timestamp column
    timestamp_cols = [
        col for col in df_all.columns
        if any(keyword in col.lower() for keyword in ['timestamp', 'time', 'date'])
    ]

    if timestamp_cols:
        time_col = timestamp_cols[0]
        df_all_sorted = df_all.sort_values(time_col).reset_index(drop=True)
        sorted_indices = df_all_sorted.index
        print(f"[TEMPORAL SPLIT] Using column '{time_col}' for time ordering")
    else:
        print("[WARN] No timestamp column found, using index-based split")
        sorted_indices = df_all.index

    # Calculate split points
    n = len(sorted_indices)
    train_end = int(n * train_pct)
    val_end = int(n * (train_pct + val_pct))

    # Split indices
    train_idx = sorted_indices[:train_end]
    val_idx = sorted_indices[train_end:val_end]
    test_idx = sorted_indices[val_end:]

    # Create splits
    train_tuple = (X_all.iloc[train_idx], y_all.iloc[train_idx], df_all.iloc[train_idx])
    val_tuple = (X_all.iloc[val_idx], y_all.iloc[val_idx], df_all.iloc[val_idx])
    test_tuple = (X_all.iloc[test_idx], y_all.iloc[test_idx], df_all.iloc[test_idx])

    print(f"[TEMPORAL SPLIT] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    return train_tuple, val_tuple, test_tuple


def per_ticker_temporal_split_data(
    ticker_feats: Dict[str, Tuple],
    tickers: List[str],
    train_pct: float = TEMPORAL_TRAIN_RATIO,
    val_pct: float = TEMPORAL_VAL_RATIO
) -> Tuple[Tuple[pd.DataFrame, pd.Series, pd.DataFrame], ...]:
    """
    Split data temporally PER TICKER, then merge.

    Strategy:
    1. For each ticker, split 60-20-20 by time
    2. Merge all train portions
    3. Merge all val portions
    4. Merge all test portions

    This preserves temporal integrity per ticker.

    Args:
        ticker_feats: Dictionary ticker -> (X, y, df)
        tickers: List of tickers to include
        train_pct: Training set percentage (default 0.60)
        val_pct: Validation set percentage (default 0.20)

    Returns:
        Tuple of (train_tuple, val_tuple, test_tuple)
        Each tuple is (X, y, df)
    """
    train_Xs, train_ys, train_dfs = [], [], []
    val_Xs, val_ys, val_dfs = [], [], []
    test_Xs, test_ys, test_dfs = [], [], []

    for ticker in tickers:
        if ticker not in ticker_feats:
            continue

        X_ticker, y_ticker, df_ticker = ticker_feats[ticker]

        if X_ticker.empty:
            continue

        # Find timestamp column
        timestamp_cols = [
            col for col in df_ticker.columns
            if any(keyword in col.lower() for keyword in ['timestamp', 'time', 'date'])
        ]

        if timestamp_cols:
            time_col = timestamp_cols[0]
            sorted_df = df_ticker.sort_values(time_col).reset_index(drop=True)
            sorted_indices = sorted_df.index.tolist()
        else:
            sorted_indices = list(range(len(df_ticker)))

        n = len(sorted_indices)
        if n == 0:
            continue

        # Calculate split points
        train_end = int(n * train_pct)
        val_end = int(n * (train_pct + val_pct))

        # Split this ticker
        train_idx = sorted_indices[:train_end]
        val_idx = sorted_indices[train_end:val_end]
        test_idx = sorted_indices[val_end:]

        if len(train_idx) > 0:
            train_Xs.append(X_ticker.iloc[train_idx])
            train_ys.append(y_ticker.iloc[train_idx])
            train_dfs.append(df_ticker.iloc[train_idx])

        if len(val_idx) > 0:
            val_Xs.append(X_ticker.iloc[val_idx])
            val_ys.append(y_ticker.iloc[val_idx])
            val_dfs.append(df_ticker.iloc[val_idx])

        if len(test_idx) > 0:
            test_Xs.append(X_ticker.iloc[test_idx])
            test_ys.append(y_ticker.iloc[test_idx])
            test_dfs.append(df_ticker.iloc[test_idx])

    # Merge all splits
    if train_Xs:
        train_tuple = (pd.concat(train_Xs), pd.concat(train_ys), pd.concat(train_dfs))
    else:
        train_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    if val_Xs:
        val_tuple = (pd.concat(val_Xs), pd.concat(val_ys), pd.concat(val_dfs))
    else:
        val_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    if test_Xs:
        test_tuple = (pd.concat(test_Xs), pd.concat(test_ys), pd.concat(test_dfs))
    else:
        test_tuple = (pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame())

    print(f"[PER-TICKER TEMPORAL] Train: {len(train_tuple[0])}, Val: {len(val_tuple[0])}, Test: {len(test_tuple[0])}")

    return train_tuple, val_tuple, test_tuple
