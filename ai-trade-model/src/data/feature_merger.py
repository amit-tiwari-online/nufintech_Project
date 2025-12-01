"""
Feature Merger Module
=====================

Utilities for merging features from multiple tickers.
Handles feature space unification and data concatenation.
"""

import pandas as pd
from typing import Dict, List, Tuple


def unify_feature_space(ticker_feats: Dict[str, Tuple]) -> Dict[str, Tuple]:
    """
    Make all tickers share the same feature columns (union + reindex fill=0).

    This ensures all tickers have the same feature columns, filling missing
    features with 0. This is necessary when different tickers may have
    slightly different feature sets due to quantile binning or other
    per-ticker transformations.

    Args:
        ticker_feats: Dictionary mapping ticker -> (X, y, df)

    Returns:
        Unified dictionary with same feature columns for all tickers

    Example:
        >>> ticker_feats = {
        ...     'AAPL': (X_aapl, y_aapl, df_aapl),
        ...     'MSFT': (X_msft, y_msft, df_msft)
        ... }
        >>> unified = unify_feature_space(ticker_feats)
        >>> # Now all X have same columns
    """
    # Get union of all feature columns
    all_cols = sorted(set().union(*[set(X.columns) for X, _, _ in ticker_feats.values()]))
    all_cols = pd.Index(all_cols)

    unified = {}
    for ticker, (X, y, df) in ticker_feats.items():
        # Reindex to include all columns, fill missing with 0
        Xn = X.reindex(columns=all_cols, fill_value=0.0)
        unified[ticker] = (Xn, y, df)

    return unified


def merge_tickers(ticker_map: Dict[str, Tuple], tickers: List[str]) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Concatenate features from multiple tickers.

    Args:
        ticker_map: Dictionary mapping ticker -> (X, y, df)
        tickers: List of ticker symbols to merge

    Returns:
        Tuple of (X_merged, y_merged, df_merged)

    Example:
        >>> X, y, df = merge_tickers(ticker_feats, ['AAPL', 'MSFT', 'GOOGL'])
        >>> print(f"Merged {len(X)} samples from {len(tickers)} tickers")
    """
    Xs, ys, dfs = [], [], []

    for ticker in tickers:
        if ticker not in ticker_map:
            continue
        Xs.append(ticker_map[ticker][0])
        ys.append(ticker_map[ticker][1])
        dfs.append(ticker_map[ticker][2])

    if not Xs:
        return pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame()

    return pd.concat(Xs, axis=0), pd.concat(ys, axis=0), pd.concat(dfs, axis=0)


def split_by_ticker(X: pd.DataFrame, y: pd.Series, df: pd.DataFrame,
                   symbol_col: str = 'symbol') -> Dict[str, Tuple]:
    """
    Split merged data back into per-ticker format.

    Args:
        X: Merged feature DataFrame
        y: Merged labels
        df: Merged raw data
        symbol_col: Column name containing ticker symbols

    Returns:
        Dictionary mapping ticker -> (X, y, df)
    """
    ticker_data = {}

    if symbol_col not in df.columns:
        raise ValueError(f"Column '{symbol_col}' not found in dataframe")

    for ticker in df[symbol_col].unique():
        mask = df[symbol_col] == ticker
        ticker_data[ticker] = (
            X[mask],
            y[mask],
            df[mask]
        )

    return ticker_data
