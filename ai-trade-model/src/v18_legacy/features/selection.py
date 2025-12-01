"""
Feature Selection and Unification
==================================

This module handles:
- Building feature tables for multiple tickers
- Unifying feature space across tickers (handle schema drift)
- Merging ticker features
"""

import pandas as pd
from typing import Dict, List, Tuple

from ..config import TARGET_COL, TICKER_TO_SECTOR
from .engineering import build_features, build_label


def build_feature_table_for_tickers(
    tickers: List[str],
    load_ticker_fn
) -> Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """
    Build features for a list of tickers.

    This function:
    1. Loads data for each ticker
    2. Builds features using build_features()
    3. Builds labels from TARGET_COL
    4. Aligns indices
    5. Returns dictionary mapping ticker -> (X, y, original_df)

    Args:
        tickers: List of ticker symbols
        load_ticker_fn: Function to load ticker data (ticker, sector) -> DataFrame

    Returns:
        Dictionary: ticker -> (X, y, original_df)
            X: Feature DataFrame
            y: Label Series
            original_df: Original aligned DataFrame
    """
    result = {}

    for ticker in tickers:
        sector = TICKER_TO_SECTOR.get(ticker)
        if not sector:
            print(f"[SKIP] {ticker}: Unknown sector")
            continue

        df = load_ticker_fn(ticker, sector)
        if df.empty or TARGET_COL not in df.columns:
            print(f"[SKIP] {ticker}: No data or missing {TARGET_COL}")
            continue

        X_raw = build_features(df)
        y = build_label(df[TARGET_COL])

        # Align indices (in case some rows were dropped during feature engineering)
        idx = X_raw.index.intersection(y.index)
        X, y, df_aligned = X_raw.loc[idx], y.loc[idx], df.loc[idx]

        result[ticker] = (X, y, df_aligned)
        print(f"[LOADED] {ticker}: X={X.shape}, y={y.shape}, loss_rate={y.mean():.3f}")

    return result


def unify_feature_space(
    ticker_feats: Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]
) -> Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """
    Make all tickers share the same feature columns.

    This handles schema drift from per-symbol quantile binning:
    - Collect union of all feature columns across all tickers
    - Reindex each ticker's features to have all columns (fill missing with 0)

    Args:
        ticker_feats: Dictionary ticker -> (X, y, df)

    Returns:
        Dictionary ticker -> (X_unified, y, df) with unified feature space
    """
    # Collect all unique columns across all tickers
    all_cols = sorted(set().union(*[set(X.columns) for X, _, _ in ticker_feats.values()]))
    all_cols = pd.Index(all_cols)

    unified = {}
    for ticker, (X, y, df) in ticker_feats.items():
        # Reindex to include all columns (fill missing with 0)
        Xn = X.reindex(columns=all_cols, fill_value=0.0)
        unified[ticker] = (Xn, y, df)

    print(f"[UNIFIED] Feature space: {len(all_cols)} columns across {len(ticker_feats)} tickers")

    return unified


def merge_tickers(
    ticker_map: Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]],
    tickers: List[str]
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Concatenate features from multiple tickers.

    Args:
        ticker_map: Dictionary ticker -> (X, y, df)
        tickers: List of tickers to merge

    Returns:
        Tuple of (X_merged, y_merged, df_merged)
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

    X_merged = pd.concat(Xs, axis=0)
    y_merged = pd.concat(ys, axis=0)
    df_merged = pd.concat(dfs, axis=0)

    print(f"[MERGED] {len(tickers)} tickers: X={X_merged.shape}, y={y_merged.shape}")

    return X_merged, y_merged, df_merged
