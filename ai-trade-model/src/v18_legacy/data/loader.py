"""
Data Loading
============

This module handles loading trade data from CSV files.
"""

import os
import glob
import pandas as pd
from typing import Dict

from ..config import DATA_BASE_DIR, SYMBOL_COL, SECTOR_PERFORMANCE_CSV
from ..utils import safe_read_csv


def load_ticker_data(ticker: str, sector: str) -> pd.DataFrame:
    """
    Load long and short top_1 CSV files for a given ticker.

    File structure:
    DATA_BASE_DIR/{direction}/{sector_folder}/{ticker}_*top_1.csv

    Args:
        ticker: Ticker symbol (e.g., 'AAPL')
        sector: Sector name (e.g., 'Technology')

    Returns:
        Merged DataFrame with both long and short trades
    """
    sector_folder = sector.replace(' ', '_').lower()
    dfs = []

    for direction in ['long', 'short']:
        pattern = os.path.join(DATA_BASE_DIR, direction, sector_folder, f"{ticker}_*top_1.csv")
        files = glob.glob(pattern)

        for f in files:
            try:
                df = safe_read_csv(f)
                if df.empty:
                    continue
                df[SYMBOL_COL] = ticker
                df['direction'] = direction
                dfs.append(df)
            except Exception as e:
                print(f"[WARN] Error loading {f}: {e}")
                continue

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, axis=0, ignore_index=True)


def load_top_stocks_per_sector(perf_csv: str = SECTOR_PERFORMANCE_CSV) -> Dict[str, Dict]:
    """
    Load ticker performance report and identify top 3 stocks per sector.

    Expected CSV columns:
    - ticker
    - sector
    - total_pnl (long_pnl + short_pnl)

    Args:
        perf_csv: Path to ticker performance CSV

    Returns:
        Dictionary: sector -> {
            'all_tickers': [list of all tickers in sector],
            'top3': [top 3 tickers by total_pnl]
        }
    """
    if not os.path.exists(perf_csv):
        print(f"[WARN] Performance CSV not found: {perf_csv}")
        return {}

    df = pd.read_csv(perf_csv)

    sector_stocks = {}
    for sector in df['sector'].unique():
        sector_df = df[df['sector'] == sector].copy()
        sector_df = sector_df.sort_values('total_pnl', ascending=False)

        all_tickers = sector_df['ticker'].tolist()
        top3 = sector_df.head(3)['ticker'].tolist()

        sector_stocks[sector] = {
            'all_tickers': all_tickers,
            'top3': top3
        }

        print(f"[SECTOR] {sector}: {len(all_tickers)} tickers, Top 3: {top3}")

    return sector_stocks


def get_top_n_from_other_sectors(
    sector_stocks: Dict,
    current_sector: str,
    n: int = 10
) -> list:
    """
    Get top N tickers from all sectors EXCEPT current_sector.

    Args:
        sector_stocks: Output from load_top_stocks_per_sector()
        current_sector: Sector to exclude
        n: Number of top tickers to return

    Returns:
        List of top N ticker symbols from other sectors
    """
    result = []
    for sector, info in sector_stocks.items():
        if sector == current_sector:
            continue
        result.extend(info['top3'])

    return result[:n]


def get_all_available_tickers(sector_stocks: Dict) -> list:
    """
    Get all available tickers across all sectors.

    Args:
        sector_stocks: Output from load_top_stocks_per_sector()

    Returns:
        List of all ticker symbols
    """
    all_tickers = []
    for info in sector_stocks.values():
        all_tickers.extend(info['all_tickers'])
    return sorted(set(all_tickers))
