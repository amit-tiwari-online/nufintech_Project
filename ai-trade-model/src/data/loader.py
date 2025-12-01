"""
Data loading utilities.

This module handles loading data from various sources including
parquet files, CSV files, and cloud storage.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


def load_trade_data(
    file_path: str,
    columns: Optional[List[str]] = None,
    parse_dates: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Load trade data from parquet or CSV file.

    Args:
        file_path: Path to data file
        columns: Specific columns to load (None = all)
        parse_dates: Columns to parse as dates

    Returns:
        DataFrame with trade data

    Example:
        >>> df = load_trade_data('data/raw/trades.parquet')
        >>> df = load_trade_data('data/raw/trades.csv', parse_dates=['entry_date'])
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    logger.info(f"Loading data from {file_path}")

    if file_path.suffix == '.parquet':
        df = pd.read_parquet(file_path, columns=columns)
    elif file_path.suffix == '.csv':
        df = pd.read_csv(file_path, usecols=columns, parse_dates=parse_dates)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    return df


def load_continuous_data(
    directory: str,
    ticker: Optional[str] = None,
    indicator: Optional[str] = None
) -> pd.DataFrame:
    """
    Load continuous indicator data for a ticker.

    Args:
        directory: Path to continuous data directory
        ticker: Stock ticker (e.g., 'AAPL')
        indicator: Indicator name (e.g., 'S:NGEX')

    Returns:
        DataFrame with continuous data

    Example:
        >>> df = load_continuous_data('data/continuous/', 'AAPL', 'S:NGEX')
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    # Load based on pattern
    if ticker and indicator:
        pattern = f"{ticker}_{indicator}_*.csv"
    elif ticker:
        pattern = f"{ticker}_*.csv"
    else:
        pattern = "*.csv"

    files = list(directory.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No files found matching: {pattern}")

    logger.info(f"Loading {len(files)} continuous data files")

    # Load and concatenate all files
    dfs = []
    for file in files:
        df = pd.read_csv(file)
        dfs.append(df)

    result = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(result):,} rows of continuous data")

    return result


def validate_data(df: pd.DataFrame, required_columns: List[str]) -> None:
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

    logger.info("Data validation passed")
