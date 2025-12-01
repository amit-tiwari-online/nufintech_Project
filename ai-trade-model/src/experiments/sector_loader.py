"""
Sector Loader Module
====================

Loads and manages sector-based stock data for experiments.
Identifies top performers per sector and provides data loading utilities.
"""

import os
import glob
import pandas as pd
from typing import Dict, List, Tuple
from ..config import SECTOR_MAPPING, TICKER_TO_SECTOR, SYMBOL_COL, TARGET_COL


def load_top_stocks_per_sector(perf_csv: str) -> Dict[str, Dict]:
    """
    Load ticker performance and identify top 3 stocks per sector by total PnL.

    Args:
        perf_csv: Path to ticker performance CSV file

    Returns:
        Dictionary mapping sector -> {'top3', 'others', 'all', 'pnl'}
        where:
            - top3: List of top 3 performing tickers
            - others: List of other tickers in sector
            - all: List of all tickers in sector
            - pnl: Dictionary mapping ticker -> total_pnl

    Example:
        >>> sector_stocks = load_top_stocks_per_sector('ticker_performance.csv')
        >>> sector_stocks['Technology']['top3']
        ['AAPL', 'MSFT', 'NVDA']
    """
    df = pd.read_csv(perf_csv)
    ticker_pnl = df.groupby('ticker')['total_pnl'].sum().sort_values(ascending=False)

    sector_stocks = {}
    for sector, tickers in SECTOR_MAPPING.items():
        sector_pnl = ticker_pnl[ticker_pnl.index.isin(tickers)].sort_values(ascending=False)
        top3 = list(sector_pnl.head(3).index)
        others = list(sector_pnl.iloc[3:].index)

        sector_stocks[sector] = {
            'top3': top3,
            'others': others,
            'all': list(sector_pnl.index),
            'pnl': sector_pnl.to_dict()
        }
        print(f"{sector:30s}: Top 3 = {top3}")

    return sector_stocks


def get_top_n_from_other_sectors(sector_stocks: Dict, current_sector: str, n: int = 10) -> List[str]:
    """
    Get top N stocks from ALL other sectors combined (by PnL).

    Args:
        sector_stocks: Sector stocks dictionary from load_top_stocks_per_sector
        current_sector: Current sector to exclude
        n: Number of top stocks to return

    Returns:
        List of top N ticker symbols from other sectors

    Example:
        >>> top10_others = get_top_n_from_other_sectors(sector_stocks, 'Technology', 10)
        >>> len(top10_others)
        10
    """
    other_stocks_pnl = {}
    for sector, info in sector_stocks.items():
        if sector == current_sector:
            continue
        other_stocks_pnl.update(info['pnl'])

    sorted_stocks = sorted(other_stocks_pnl.items(), key=lambda x: x[1], reverse=True)
    return [ticker for ticker, pnl in sorted_stocks[:n]]


def get_all_available_tickers(sector_stocks: Dict) -> List[str]:
    """
    Get all available tickers across all sectors.

    Args:
        sector_stocks: Sector stocks dictionary from load_top_stocks_per_sector

    Returns:
        List of all ticker symbols
    """
    all_tickers = []
    for sector_info in sector_stocks.values():
        all_tickers.extend(sector_info['all'])
    return list(set(all_tickers))  # Remove duplicates


def load_ticker_data(ticker: str, sector: str, data_base_dir: str) -> pd.DataFrame:
    """
    Load long and short top_1 CSV files for a given ticker.

    Args:
        ticker: Ticker symbol (e.g., 'AAPL')
        sector: Sector name (e.g., 'Technology')
        data_base_dir: Base directory for trade data

    Returns:
        Combined DataFrame with both long and short trades

    Example:
        >>> df = load_ticker_data('AAPL', 'Technology', '/path/to/data')
        >>> df.columns
        Index(['symbol', 'direction', 'pnl', ...])
    """
    sector_folder = sector.replace(' ', '_').lower()
    dfs = []

    for direction in ['long', 'short']:
        pattern = os.path.join(data_base_dir, direction, sector_folder, f"{ticker}_*top_1.csv")
        files = glob.glob(pattern)

        for f in files:
            try:
                df = pd.read_csv(f, low_memory=False)
                df[SYMBOL_COL] = ticker
                df['direction'] = direction
                dfs.append(df)
            except Exception as e:
                print(f"[WARN] Error loading {f}: {e}")
                continue

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, axis=0, ignore_index=True)


def load_sector_data(sector: str, tickers: List[str], data_base_dir: str) -> pd.DataFrame:
    """
    Load data for multiple tickers in a sector.

    Args:
        sector: Sector name
        tickers: List of ticker symbols
        data_base_dir: Base directory for trade data

    Returns:
        Combined DataFrame for all tickers
    """
    dfs = []
    for ticker in tickers:
        df = load_ticker_data(ticker, sector, data_base_dir)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, axis=0, ignore_index=True)


def build_feature_table_for_tickers(tickers: List[str], sector_stocks: Dict,
                                    data_base_dir: str) -> Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """
    Build features for multiple tickers.

    Args:
        tickers: List of ticker symbols
        sector_stocks: Sector stocks dictionary
        data_base_dir: Base directory for trade data

    Returns:
        Dictionary mapping ticker -> (X, y, df_raw)
    """
    from ..features import build_v18_complete_features

    ticker_feats = {}

    for ticker in tickers:
        # Find sector for this ticker
        sector = None
        for s, info in sector_stocks.items():
            if ticker in info['all']:
                sector = s
                break

        if sector is None:
            print(f"[WARN] Ticker {ticker} not found in any sector")
            continue

        # Load data
        df = load_ticker_data(ticker, sector, data_base_dir)
        if df.empty:
            continue

        # Create label
        df['label'] = (df[TARGET_COL] < 0).astype(int)

        # Build features
        try:
            X = build_v18_complete_features(df)
            y = df['label'].loc[X.index]
            df_aligned = df.loc[X.index]

            ticker_feats[ticker] = (X, y, df_aligned)
        except Exception as e:
            print(f"[ERROR] Building features for {ticker}: {e}")
            continue

    return ticker_feats
